#!/usr/bin/env python3
"""
Plan-recovery ("T0") scorer for four speech-engine variants against outcomes.jsonl.
Standard library only; read-only; prints single summary JSON on final stdout line.

Normalisation heuristics overview:
1. DRUGS:
   - Lowercase, strip parenthetical brand/strength annotations if generic precedes,
     remove dose forms (tab, cap, syp, inj, drops, ointment, gel, cream, spray, sachet,
     lotion, suspension, solution, sr, er, xr, cr, mr, od, bd, tds, prn, forte, plus, dsr, etc.),
     dosage strengths (mg, mcg, g, ml, iu, %, w/v, w/w, numbers), and route words.
   - Expand common Indian & international brand names / abbreviations (e.g. dolo/crocin/calpol ->
     paracetamol, pan-d -> pantoprazole + domperidone, augmentin -> amoxycillin + clavulanic acid,
     shelcal -> calcium + cholecalciferol, volini -> diclofenac + linseed + methyl salicylate + menthol,
     duonase -> azelastine + fluticasone, etc.).
   - Split combination products on '+', '/', '&', 'with', 'and', ',' into individual ingredients.
   - Canonicalise spelling/salt variants to match observed reference vocabulary (e.g. amoxicillin ->
     amoxycillin, vitamin d3 -> cholecalciferol, vitamin b12/mecobalamin -> methylcobalamin,
     vitamin c -> ascorbic acid, glucosamine -> glucosamine, calcium carbonate -> calcium, etc.),
     andstrip salt suffixes (hydrochloride, sodium, potassium, maleate, tartrate, fumarate,
     besylate, mesylate, monohydrate, trihydrate, anhydrous, ip, bp, usp) except where the reference
     vocabulary retains them (e.g. sodium chloride, diclofenac/methyl salicylate/clavulanic acid/etc.).

2. TESTS:
   - Map free-text lab/imaging/diagnostic test strings to one or more canonical tests from the
     fixed 81-item vocabulary via ordered keyword/regex rules (specific before general, e.g.
     "urine culture" before "culture" and "urine routine"; "xray chest" before "xray other";
     "usg abdomen" -> "usg abdomen pelvis" before "usg other"). Composite panels like "lft kft"
     or "cbc esr crp" can emit multiple canonical tests if clearly denoted, though each rule
     checks non-overlapping concepts carefully. Unmatched strings are dropped.

3. PROCEDURES:
   - Map free-text procedures/surgeries to the fixed 34-item canonical procedure list using
     anatomical + procedural keyword rules (e.g. tkr/knee arthroplasty -> knee replacement,
     septoplasty/fess/turbinate -> ent nasal surgery, lap chole -> cholecystectomy, intra-articular
     injection / nerve block / epidural -> injection or block). Unmatched strings are dropped.

4. REFERRALS:
   - Lowercase, strip "referral to", "consult", "opinion", "department of", "dr", etc.
   - Map specialist nouns/adjectives and abbreviations to canonical specialty names
     (e.g. cardiologist/cardiac -> cardiology, ortho/orthopedist -> orthopaedics,
     gynec/obg/obstetrics -> gynaecology, ent specialist/otolaryngology -> ent,
     physio/rehab -> physiotherapy, dietitian/nutritionist -> dietetics, chest/resp -> pulmonology,
     physician/general medicine/md medicine -> internal medicine, etc.).
"""

import json
import math
import os
import re
import sys

BASE_DIR = "/home/eta/oc/fable/sttft-v2-20261205/evalrun"
OUTCOMES_PATH = os.path.join(BASE_DIR, "outcomes.jsonl")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

ENGINES = ["saaras_fill", "mini", "mini_ctc_base", "ft_v2_nohint"]
REQUIRED_ENGINES = ["mini", "mini_ctc_base", "ft_v2_nohint"]
RUNS = [1, 2, 3]
PROB_THRESHOLD = 0.30

IGNORE_T0 = {"other test", "other surgery"}

# ---------------------------------------------------------------------------
# Canonical vocabularies
# ---------------------------------------------------------------------------

CANONICAL_TESTS = {
    "fasting glucose", "post-prandial glucose", "random glucose", "hba1c", "cbc",
    "esr", "crp", "lipid profile", "lipoprotein", "lft", "kft", "creatinine",
    "urea", "electrolytes", "thyroid", "vitamin d", "vitamin b12", "calcium",
    "uric acid", "urine routine", "urine culture", "culture", "ecg", "echo",
    "tmt", "holter", "coronary angiogram", "xray chest", "xray spine",
    "xray knee", "xray shoulder", "xray hip pelvis", "xray other", "mri brain",
    "mri spine", "mri knee", "mri shoulder", "mri other", "ct brain", "ct chest",
    "ct abdomen", "ct other", "usg abdomen pelvis", "usg pelvis", "usg breast",
    "usg other", "doppler", "mammography", "pap smear", "endoscopy",
    "colonoscopy", "prolactin", "fsh lh", "testosterone", "amh", "insulin",
    "hbsag", "hcv", "hiv", "vdrl", "pt inr", "aptt", "troponin", "blood gas",
    "serology", "stool", "semen analysis", "audiogram", "nerve conduction",
    "eeg", "dexa", "iron studies", "pregnancy test", "blood group",
    "rheumatoid factor", "pft", "biopsy", "allergy test", "homocysteine",
    "hormone other", "hpv",
}

CANONICAL_PROCEDURES = {
    "knee replacement", "hip replacement", "acl reconstruction",
    "knee arthroscopy", "shoulder arthroscopy", "spine surgery",
    "fracture fixation", "hand surgery", "hernia repair", "cholecystectomy",
    "appendectomy", "anorectal surgery", "hysterectomy", "caesarean or delivery",
    "gynaec procedure", "ent nasal surgery", "tonsillectomy", "ear surgery",
    "neck or gland surgery", "stone surgery", "prostate surgery", "circumcision",
    "hydrocele varicocele", "varicose vein procedure", "excision or drainage",
    "laparoscopic surgery other", "cardiac intervention", "injection or block",
    "derm cosmetic procedure", "dialysis", "eye surgery", "dental procedure",
    "biopsy or fna", "ortho other",
}


# ---------------------------------------------------------------------------
# 1. DRUG NORMALISER
# ---------------------------------------------------------------------------

# Brand / combination expansions -> list of canonical ingredient strings
BRAND_MAP = {
    "dolo": ["paracetamol"],
    "crocin": ["paracetamol"],
    "calpol": ["paracetamol"],
    "pacimol": ["paracetamol"],
    "sumo l": ["paracetamol"],
    "p 650": ["paracetamol"],
    "p 500": ["paracetamol"],
    "pcm": ["paracetamol"],
    "acetaminophen": ["paracetamol"],
    "tylenol": ["paracetamol"],
    "ultracet": ["tramadol", "paracetamol"],
    "zerodol": ["aceclofenac"],
    "zerodol p": ["aceclofenac", "paracetamol"],
    "zerodol sp": ["aceclofenac", "paracetamol", "serratiopeptidase"],
    "zerodol mr": ["aceclofenac", "thiocolchicoside"],
    "zerodol th": ["aceclofenac", "thiocolchicoside"],
    "hifenac": ["aceclofenac"],
    "hifenac p": ["aceclofenac", "paracetamol"],
    "hifenac d": ["aceclofenac", "paracetamol", "serratiopeptidase"],
    "hifenac mr": ["aceclofenac", "thiocolchicoside"],
    "aceclo": ["aceclofenac"],
    "aceclo plus": ["aceclofenac", "paracetamol"],
    "signoflam": ["aceclofenac", "paracetamol", "serratiopeptidase"],
    "combiflam": ["ibuprofen", "paracetamol"],
    "brufen": ["ibuprofen"],
    "voveran": ["diclofenac"],
    "dynapar": ["diclofenac"],
    "reactin": ["diclofenac"],
    "volini": ["diclofenac", "linseed", "methyl salicylate", "menthol"],
    "volitra": ["diclofenac", "linseed", "methyl salicylate", "menthol"],
    "omnigel": ["diclofenac", "linseed", "methyl salicylate", "menthol"],
    "moov": ["methyl salicylate", "menthol"],
    "nucoxia": ["etoricoxib"],
    "etoshine": ["etoricoxib"],
    "retavel": ["etoricoxib"],
    "etody": ["etoricoxib"],
    "meftal": ["mefenamic acid"],
    "meftal spas": ["mefenamic acid", "dicyclomine"],
    "cyclopam": ["dicyclomine", "paracetamol"],
    "buscopan": ["hyoscine"],
    "myoril": ["thiocolchicoside"],
    "pan": ["pantoprazole"],
    "pantocid": ["pantoprazole"],
    "pantop": ["pantoprazole"],
    "pan 40": ["pantoprazole"],
    "pan d": ["pantoprazole", "domperidone"],
    "pantocid d": ["pantoprazole", "domperidone"],
    "pantocid dsr": ["pantoprazole", "domperidone"],
    "pantop d": ["pantoprazole", "domperidone"],
    "pantop dsr": ["pantoprazole", "domperidone"],
    "pan it": ["pantoprazole", "itopride"],
    "pantocid it": ["pantoprazole", "itopride"],
    "nexpro": ["esomeprazole"],
    "nexpro rd": ["esomeprazole", "domperidone"],
    "nexpro l": ["esomeprazole", "levosulpiride"],
    "sompraz": ["esomeprazole"],
    "sompraz d": ["esomeprazole", "domperidone"],
    "sompraz it": ["esomeprazole", "itopride"],
    "razo": ["rabeprazole"],
    "razo d": ["rabeprazole", "domperidone"],
    "rabicip": ["rabeprazole"],
    "rabicip d": ["rabeprazole", "domperidone"],
    "omez": ["omeprazole"],
    "omez d": ["omeprazole", "domperidone"],
    "ganaton": ["itopride"],
    "mucaine": ["oxetacaine", "aluminium hydroxide", "magnesium"],
    "digene": ["aluminium hydroxide", "magnesium", "simethicone"],
    "gelusil": ["aluminium hydroxide", "magnesium", "simethicone"],
    "gaviscon": ["sod alginate", "sod bicarb", "calcium"],
    "sucrafil": ["sucralfate"],
    "udiliv": ["ursodeoxycholic acid"],
    "ursocol": ["ursodeoxycholic acid"],
    "duphalac": ["lactulose"],
    "looze": ["lactulose"],
    "cremaffin": ["liquid paraffin", "magnesium"],
    "cremaffin plus": ["liquid paraffin", "magnesium", "sodium picosulfate"],
    "softovac": ["ispaghula"],
    "fybogel": ["ispaghula"],
    "isabgol": ["ispaghula"],
    "psyllium": ["ispaghula"],
    "psyllium husk": ["ispaghula"],
    "ispaghula husk": ["ispaghula"],
    "monocef": ["ceftriaxone"],
    "taxim o": ["cefixime"],
    "zifi": ["cefixime"],
    "ceftum": ["cefuroxime"],
    "augmentin": ["amoxycillin", "clavulanic acid"],
    "amoxyclav": ["amoxycillin", "clavulanic acid"],
    "amoxiclav": ["amoxycillin", "clavulanic acid"],
    "co amoxiclav": ["amoxycillin", "clavulanic acid"],
    "co-amoxiclav": ["amoxycillin", "clavulanic acid"],
    "clavam": ["amoxycillin", "clavulanic acid"],
    "moxikind cv": ["amoxycillin", "clavulanic acid"],
    "mox": ["amoxycillin"],
    "novamox": ["amoxycillin"],
    "azithral": ["azithromycin"],
    "azee": ["azithromycin"],
    "zithromax": ["azithromycin"],
    "ciplox": ["ciprofloxacin"],
    "flagyl": ["metronidazole"],
    "metrogyl": ["metronidazole"],
    "norflox": ["norfloxacin"],
    "norflox tz": ["norfloxacin", "tinidazole"],
    "oflox": ["ofloxacin"],
    "oflox oz": ["ofloxacin", "ornidazole"],
    "zenflox oz": ["ofloxacin", "ornidazole"],
    "doxy": ["doxycycline"],
    "betadine": ["povidone iodine"],
    "wokadine": ["povidone iodine"],
    "candid": ["clotrimazole"],
    "allegra": ["fexofenadine"],
    "cetrizine": ["cetirizine"],
    "okacet": ["cetirizine"],
    "zyrtec": ["cetirizine"],
    "levocet": ["levocetirizine"],
    "xyzal": ["levocetirizine"],
    "montair": ["montelukast"],
    "montair lc": ["montelukast", "levocetirizine"],
    "montek lc": ["montelukast", "levocetirizine"],
    "telekast l": ["montelukast", "levocetirizine"],
    "bilasure": ["bilastine"],
    "biluma": ["bilastine"],
    "atarax": ["hydroxyzine"],
    "avil": ["pheniramine"],
    "sinarest": ["paracetamol", "phenylephrine", "chlorpheniramine"],
    "wikoryl": ["paracetamol", "phenylephrine", "chlorpheniramine"],
    "alex": ["dextromethorphan", "chlorpheniramine", "phenylephrine"],
    "ascoril": ["ambroxol", "levosalbutamol", "guaiphenesin"],
    "duolin": ["ipratropium", "levosalbutamol"],
    "asthalin": ["salbutamol"],
    "budecort": ["budesonide"],
    "foracort": ["formoterol", "budesonide"],
    "seretide": ["salmeterol", "fluticasone"],
    "avamys": ["fluticasone"],
    "flomist": ["fluticasone"],
    "duonase": ["azelastine", "fluticasone"],
    "dymista": ["azelastine", "fluticasone"],
    "furamist az": ["azelastine", "fluticasone"],
    "metosartan": ["metoprolol", "telmisartan"],
    "nasonex": ["mometasone"],
    "metrogyl dg": ["metronidazole", "chlorhexidine"],
    "otrivin": ["xylometazoline"],
    "nasoclear": ["sodium chloride"],
    "normal saline": ["sodium chloride"],
    "saline nasal": ["sodium chloride"],
    "saline drops": ["sodium chloride"],
    "saline spray": ["sodium chloride"],
    "isotonic saline": ["sodium chloride"],
    "shelcal": ["calcium", "cholecalciferol"],
    "shelcal hd": ["calcium", "cholecalciferol"],
    "shelcal xt": ["calcium", "cholecalciferol", "methylcobalamin", "folic acid"],
    "cipcal": ["calcium", "cholecalciferol"],
    "gemcal": ["calcium", "calcitriol"],
    "ostocalcium": ["calcium", "cholecalciferol"],
    "uprise d3": ["cholecalciferol"],
    "arachitol": ["cholecalciferol"],
    "calcirol": ["cholecalciferol"],
    "d rise": ["cholecalciferol"],
    "neurobion": ["methylcobalamin"],
    "neurobion forte": ["methylcobalamin"],
    "nervijen": ["methylcobalamin"],
    "methycobal": ["methylcobalamin"],
    "nurokind": ["methylcobalamin"],
    "nurokind lc": ["methylcobalamin", "levocarnitine", "folic acid"],
    "pregabalin m": ["pregabalin", "methylcobalamin"],
    "pregalin m": ["pregabalin", "methylcobalamin"],
    "gabapin nt": ["gabapentin", "nortriptyline"],
    "limcee": ["ascorbic acid"],
    "celin": ["ascorbic acid"],
    "folvite": ["folic acid"],
    "orofer xt": ["ferrous ascorbate", "folic acid"],
    "autrin": ["iron", "folic acid"],
    "livogen": ["iron", "folic acid"],
    "evion": ["tocopheryl"],
    "becosules": ["vitamins"],
    "supradyn": ["vitamins"],
    "zincovit": ["vitamins"],
    "revital": ["vitamins"],
    "a to z": ["vitamins"],
    "rosuvas": ["rosuvastatin"],
    "rozavel": ["rosuvastatin"],
    "crestor": ["rosuvastatin"],
    "atorva": ["atorvastatin"],
    "lipitor": ["atorvastatin"],
    "ecosprin": ["aspirin"],
    "ecosprin av": ["aspirin", "atorvastatin"],
    "clopilet": ["clopidogrel"],
    "plavix": ["clopidogrel"],
    "stamlo": ["amlodipine"],
    "amlong": ["amlodipine"],
    "telma": ["telmisartan"],
    "telma am": ["telmisartan", "amlodipine"],
    "telma h": ["telmisartan", "hydrochlorothiazide"],
    "concor": ["bisoprolol"],
    "met xl": ["metoprolol"],
    "betaloc": ["metoprolol"],
    "lasix": ["furosemide"],
    "dytor": ["torsemide"],
    "arkamin": ["clonidine"],
    "cilacar": ["cilnidipine"],
    "glycomet": ["metformin"],
    "glucophage": ["metformin"],
    "januvia": ["sitagliptin"],
    "janumet": ["sitagliptin", "metformin"],
    "galvus": ["vildagliptin"],
    "galvus met": ["vildagliptin", "metformin"],
    "jardiance": ["empagliflozin"],
    "forxiga": ["dapagliflozin"],
    "amaryl": ["glimepiride"],
    "thyronorm": ["levothyroxine"],
    "eltroxin": ["levothyroxine"],
    "urimax": ["tamsulosin"],
    "urimax d": ["tamsulosin", "dutasteride"],
    "veltam": ["tamsulosin"],
    "mirbeg": ["mirabegron"],
    "mirago": ["mirabegron"],
    "pause": ["tranexamic acid"],
    "trapic": ["tranexamic acid"],
    "tranexa": ["tranexamic acid"],
    "xylocaine": ["lidocaine"],
    "lignocaine": ["lidocaine"],
    "lox": ["lidocaine"],
    "peglec": ["polyethylene glycol"],
    "pegihep": ["polyethylene glycol"],
    "movicol": ["polyethylene glycol"],
    "laxopeg": ["polyethylene glycol"],
    "gardasil": ["human papillomavirus valent types", "vaccine recombinant"],
    "gardasil 9": ["human papillomavirus valent types", "vaccine recombinant"],
    "cervarix": ["human papillomavirus valent types", "vaccine recombinant"],
    "cervavac": ["human papillomavirus valent types", "vaccine recombinant"],
    "hpv vaccine": ["human papillomavirus valent types", "vaccine recombinant"],
}

# Single-ingredient canonicalisation map (after cleaning dose forms & salts)
INGREDIENT_SYNONYMS = {
    "acetaminophen": "paracetamol",
    "pcm": "paracetamol",
    "amoxicillin": "amoxycillin",
    "amoxycillin": "amoxycillin",
    "clavulanate": "clavulanic acid",
    "potassium clavulanate": "clavulanic acid",
    "clavulanic": "clavulanic acid",
    "vitamin d3": "cholecalciferol",
    "vit d3": "cholecalciferol",
    "vitamin d": "cholecalciferol",
    "vit d": "cholecalciferol",
    "colecalciferol": "cholecalciferol",
    "cholecalciferol": "cholecalciferol",
    "calcitriol": "calcitrol",
    "calcitrol": "calcitrol",
    "vitamin b12": "methylcobalamin",
    "vit b12": "methylcobalamin",
    "mecobalamin": "methylcobalamin",
    "cyanocobalamin": "methylcobalamin",
    "cobalamin": "methylcobalamin",
    "vitamin c": "ascorbic acid",
    "vit c": "ascorbic acid",
    "ascorbate": "ascorbic acid",
    "vitamin e": "tocopheryl",
    "vit e": "tocopheryl",
    "tocopherol": "tocopheryl",
    "alpha tocopherol": "tocopheryl",
    "tocopheryl acetate": "tocopheryl",
    "vitamin b9": "folic acid",
    "folate": "folic acid",
    "l methylfolate": "folic acid",
    "methylfolate": "folic acid",
    "vitamin k2": "vit k2",
    "vitamin k2 7": "vit k2",
    "vit k2 7": "vit k2",
    "menaquinone": "vit k2",
    "mk 7": "vit k2",
    "multivitamin": "vitamins",
    "multivitamins": "vitamins",
    "b complex": "vitamins",
    "vitamin b complex": "vitamins",
    "calcium carbonate": "calcium",
    "calcium citrate": "calcium",
    "calcium citrate malate": "calcium",
    "elemental calcium": "calcium",
    "calcium aspartate": "calcium",
    "calcium orotate": "calcium",
    "calcium gluconate": "calcium",
    "calcium phosphate": "calcium",
    "coral calcium": "calcium",
    "magnesium hydroxide": "magnesium",
    "magnesium oxide": "magnesium",
    "magnesium glycinate": "magnesium",
    "magnesium bisglycinate": "magnesium",
    "magnesium sulphate": "magnesium",
    "magnesium citrate": "magnesium",
    "milk of magnesia": "magnesium",
    "sodium alginate": "sod alginate",
    "sodium bicarbonate": "sod bicarb",
    "sodium chloride": "sodium chloride",
    "normal saline": "sodium chloride",
    "saline": "sodium chloride",
    "nacl": "sodium chloride",
    "lignocaine": "lidocaine",
    "benzocaine": "benzocaine",
    "linseed oil": "linseed",
    "flaxseed oil": "linseed",
    "virgin linseed oil": "linseed",
    "oleum lini": "linseed",
    "coq10": "coenzyme q10",
    "ubiquinone": "coenzyme q10",
    "ubiquinol": "coenzyme q10",
    "ubidecarenone": "coenzyme q10",
    "ala": "alpha lipoic acid",
    "thioctic acid": "alpha lipoic acid",
    "lipoic acid": "alpha lipoic acid",
    "r alpha lipoic acid": "alpha lipoic acid",
    "cpm": "chlorpheniramine",
    "chlorpheniramine maleate": "chlorpheniramine",
    "cetrizine": "cetirizine",
    "levocetrizine": "levocetirizine",
    "dicycloverine": "dicyclomine",
    "ispaghula husk": "ispaghula",
    "psyllium": "ispaghula",
    "psyllium husk": "ispaghula",
    "isabgol": "ispaghula",
    "lactitol monohydrate": "lactitol",
    "povidone": "povidone iodine",
    "betadine": "povidone iodine",
    "iodopovidone": "povidone iodine",
    "collagen": "collagen peptide",
    "collagen peptides": "collagen peptide",
    "undenatured collagen": "collagen peptide",
    "undenatured type ii collagen": "collagen peptide",
    "collagen type ii": "collagen peptide",
    "collagen type 2": "collagen peptide",
    "uc ii": "collagen peptide",
    "rosehip extract": "rose hip extract",
    "rosehip": "rose hip extract",
    "rose hip": "rose hip extract",
    "curcuma longa": "curcumin",
    "turmeric extract": "curcumin",
    "nano curcumin": "curcumin",
    "glucosamine": "glucosamine sulphate potassium chloride",
    "glucosamine sulfate": "glucosamine sulphate potassium chloride",
    "glucosamine sulphate": "glucosamine sulphate potassium chloride",
    "glucosamine hydrochloride": "glucosamine sulphate potassium chloride",
    "omega 3": "omega-3 fatty acids",
    "omega 3 fatty acid": "omega-3 fatty acids",
    "omega 3 fatty acids": "omega-3 fatty acids",
    "fish oil": "omega-3 fatty acids",
    "epa dha": "omega-3 fatty acids",
    "udca": "ursodeoxycholic acid",
    "ursodiol": "ursodeoxycholic acid",
    "peg": "polyethylene glycol",
    "peg 3350": "polyethylene glycol",
    "macrogol": "polyethylene glycol",
    "thyroxine": "levothyroxine",
    "l thyroxine": "levothyroxine",
    "thyroxine sodium": "levothyroxine",
    "guaifenesin": "guaiphenesin",
    "salbutamol": "salbutamol",
    "albuterol": "salbutamol",
    "ipratropium bromide": "ipratropium",
    "tiotropium bromide": "tiotropium",
    "fluticasone propionate": "fluticasone",
    "fluticasone furoate": "fluticasone",
    "mometasone furoate": "mometasone",
    "beclomethasone dipropionate": "beclomethasone",
    "clobetasol propionate": "clobetasol",
    "betamethasone valerate": "betamethasone",
    "betamethasone dipropionate": "betamethasone",
    "fusidic": "fusidic acid",
    "sodium fusidate": "fusidic acid",
    "mupirocin": "mupirocin",
    "hyaluronic": "hyaluronic acid",
    "sodium hyaluronate": "hyaluronic acid",
    "carboxymethylcellulose": "carboxymethylcellulose",
    "cmc": "carboxymethylcellulose",
}

DOSE_FORM_WORDS = {
    "tab", "tablet", "tablets", "tabs",
    "cap", "capsule", "capsules", "caps", "softgel", "softgels",
    "syp", "syrup", "susp", "suspension", "elixir", "linctus", "dry",
    "inj", "injection", "injections", "iv", "im", "sc", "infusion", "vial", "ampoule",
    "drop", "drops", "eyedrops", "eardrops", "nasal", "eye", "ear", "otic", "ophthalmic",
    "spray", "inhaler", "mdi", "rotacap", "rotacaps", "respule", "respules", "neb", "nebuliser", "nebulizer",
    "oint", "ointment", "cream", "gel", "lotion", "topical", "emulgel", "roll", "patch", "transdermal",
    "powder", "sachet", "sachets", "granules", "gargle", "mouthwash", "paint", "wash", "soap", "shampoo", "foam", "suppository", "pessary", "enema",
    "sr", "er", "xr", "cr", "mr", "dr", "ec", "la", "xl", "dsr", "rd", "dt", "md", "od", "bd", "tds", "tid", "qid", "hs", "sos", "prn", "stat",
    "forte", "plus", "max", "ultra", "advance", "advanced", "junior", "paediatric", "pediatric", "kids",
    "oral", "liquid", "solution", "sol", "aqueous",
    "ip", "bp", "usp",
}

SALT_SUFFIX_WORDS = {
    "hydrochloride", "hcl", "dihydrochloride",
    "maleate", "fumarate", "tartrate", "succinate", "citrate", "oxalate",
    "besylate", "besilate", "mesylate", "mesilate", "tosylate",
    "monohydrate", "dihydrate", "trihydrate", "hemihydrate", "hydrate", "anhydrous",
    "acetate", "propionate", "furoate", "valerate", "dipropionate", "butyrate",
    "bromide", "nitrate", "phosphate", "sulfate", "sulphate", "gluconate", "lactate",
    "calcium",  # only stripped as trailing salt on statins like atorvastatin calcium / rosuvastatin calcium
}

# Salts sodium/potassium stripped ONLY when attached to a drug base (not standalone sodium chloride / potassium chloride)
NA_K_BASES = {
    "diclofenac", "pantoprazole", "esomeprazole", "rabeprazole", "omeprazole",
    "montelukast", "levothyroxine", "thyroxine", "naproxen", "losartan",
    "warfarin", "pravastatin", "fluvastatin", "valproate", "divalproex",
    "fusidate", "alginate", "bicarbonate", "hyaluronate", "cromoglycate",
    "picosulfate", "picosulphate",
}


def _clean_drug_fragment(frag: str) -> list[str]:
    """Clean a single ingredient fragment into 0 or more canonical drug names."""
    s = frag.lower().strip()
    if not s:
        return []

    # Check HPV vaccine pattern before stripping numbers/words
    if "papillomavirus" in s or ("hpv" in s and "vaccin" in s):
        return ["human papillomavirus valent types", "vaccine recombinant"]

    # Normalise punctuation to spaces (keep hyphens momentarily for omega-3, vit k2-7)
    s = re.sub(r"[()\[\]{}]", " ", s)
    # Remove strengths/units: e.g. 500mg, 650 mg, 0.05%, 60000 iu, 60k, 5ml, 10mcg/ml
    s = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|gm|kg|ml|l|iu|u|units?|%|w/w|w/v|v/v|k|lakhs?|million|m|meq|mmol)(?:/\w+)?\b",
        " ",
        s,
    )
    # Preserve specific numbered vitamins/nutrients before stripping standalone numbers
    s = re.sub(r"\bvit(?:amin)?\s*d\s*3\b", "cholecalciferol", s)
    s = re.sub(r"\bvit(?:amin)?\s*b\s*12\b", "methylcobalamin", s)
    s = re.sub(r"\bvit(?:amin)?\s*b\s*9\b", "folic acid", s)
    s = re.sub(r"\bvit(?:amin)?\s*b\s*6\b", "pyridoxine", s)
    s = re.sub(r"\bvit(?:amin)?\s*b\s*1\b", "thiamine", s)
    s = re.sub(r"\bvit(?:amin)?\s*b\s*2\b", "riboflavin", s)
    s = re.sub(r"\bvit(?:amin)?\s*k\s*2(?:\s*[- ]\s*7)?\b", "vit k2", s)
    s = re.sub(r"\bco\s*[- ]?\s*enzyme\s*q\s*10\b", "coenzyme q10", s)
    s = re.sub(r"\bco\s*q\s*10\b", "coenzyme q10", s)
    s = re.sub(r"\bomega\s*[- ]?\s*3(?:\s*fatty\s*acids?)?\b", "omega3fattyacids", s)

    # Strip remaining standalone numbers
    s = re.sub(r"\b\d+(?:\.\d+)?\b", " ", s)
    s = re.sub(r"[-_.:;*'\"`~]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    if not s:
        return []

    if s in BRAND_MAP:
        return list(BRAND_MAP[s])

    # Remove dose form words
    tokens = [t for t in s.split() if t not in DOSE_FORM_WORDS]
    if not tokens:
        return []
    s2 = " ".join(tokens)

    if s2 in BRAND_MAP:
        return list(BRAND_MAP[s2])
    if s2 in INGREDIENT_SYNONYMS:
        return [INGREDIENT_SYNONYMS[s2]]

    # Special compound checks before stripping salt words
    results = []
    if "calcium aspartate" in s2:
        return ["calcium", "aspartate"]
    if "calcium orotate" in s2:
        return ["calcium", "orotate"]
    if "glucosamine" in s2:
        return ["glucosamine sulphate potassium chloride"]
    if "omega3fattyacids" in s2:
        return ["omega-3 fatty acids"]

    # Strip trailing salt words (careful not to strip standalone "calcium", "magnesium", "sodium chloride")
    while len(tokens) > 1 and tokens[-1] in SALT_SUFFIX_WORDS:
        # Don't strip "calcium" unless preceded by statin/drug
        if tokens[-1] == "calcium" and not tokens[0].endswith("statin"):
            break
        tokens.pop()

    # Handle sodium / potassium attached to a drug base (e.g. diclofenac sodium, pantoprazole sodium, losartan potassium)
    if len(tokens) == 2:
        if tokens[1] in ("sodium", "potassium") and (
            tokens[0] in NA_K_BASES or tokens[0].endswith(("prazole", "sartan", "statin", "penem", "cillin", "cef"))
        ):
            tokens = [tokens[0]]
        elif tokens[0] in ("sodium", "potassium") and tokens[1] in ("alginate", "bicarbonate"):
            if tokens[1] == "alginate":
                return ["sod alginate"]
            return ["sod bicarb"]
        elif tokens[0] == "potassium" and tokens[1] == "clavulanate":
            return ["clavulanic acid"]

    s3 = " ".join(tokens).strip()
    if not s3:
        return []

    if s3 in BRAND_MAP:
        return list(BRAND_MAP[s3])
    if s3 in INGREDIENT_SYNONYMS:
        return [INGREDIENT_SYNONYMS[s3]]

    # Substring fallback for messy free text
    if "paracetamol" in s3 or "acetaminophen" in s3:
        return ["paracetamol"]
    if "cholecalciferol" in s3:
        return ["cholecalciferol"]
    if "methylcobalamin" in s3 or "mecobalamin" in s3:
        return ["methylcobalamin"]
    if "amoxicillin" in s3 or "amoxycillin" in s3:
        return ["amoxycillin"]
    if "clavulan" in s3:
        return ["clavulanic acid"]
    if "aceclofenac" in s3 or "acceclofenac" in s3:
        return ["aceclofenac"]
    if "diclofenac" in s3:
        return ["diclofenac"]
    if "pantoprazole" in s3:
        return ["pantoprazole"]
    if "esomeprazole" in s3:
        return ["esomeprazole"]
    if "rabeprazole" in s3:
        return ["rabeprazole"]
    if "omeprazole" in s3:
        return ["omeprazole"]
    if "domperidone" in s3:
        return ["domperidone"]
    if "itopride" in s3:
        return ["itopride"]
    if "levosulpiride" in s3:
        return ["levosulpiride"]
    if "montelukast" in s3:
        return ["montelukast"]
    if "levocetirizine" in s3 or "levocetrizine" in s3:
        return ["levocetirizine"]
    if "cetirizine" in s3 or "cetrizine" in s3:
        return ["cetirizine"]
    if "fexofenadine" in s3:
        return ["fexofenadine"]
    if "bilastine" in s3:
        return ["bilastine"]
    if "azelastine" in s3:
        return ["azelastine"]
    if "fluticasone" in s3:
        return ["fluticasone"]
    if "mometasone" in s3:
        return ["mometasone"]
    if "budesonide" in s3:
        return ["budesonide"]
    if "formoterol" in s3:
        return ["formoterol"]
    if "salmeterol" in s3:
        return ["salmeterol"]
    if "serratiopeptidase" in s3:
        return ["serratiopeptidase"]
    if "thiocolchicoside" in s3:
        return ["thiocolchicoside"]
    if "etoricoxib" in s3:
        return ["etoricoxib"]
    if "mefenamic" in s3:
        return ["mefenamic acid"]
    if "tranexamic" in s3:
        return ["tranexamic acid"]
    if "ursodeoxycholic" in s3:
        return ["ursodeoxycholic acid"]
    if "hyaluronic" in s3 or "hyaluronate" in s3:
        return ["hyaluronic acid"]
    if "carboxymethylcellulose" in s3:
        return ["carboxymethylcellulose"]
    if "povidone" in s3 and "iodine" in s3:
        return ["povidone iodine"]
    if "chlorhexidine" in s3:
        return ["chlorhexidine"]
    if "polyethylene glycol" in s3 or "macrogol" in s3:
        return ["polyethylene glycol"]
    if "ispaghula" in s3 or "psyllium" in s3:
        return ["ispaghula"]
    if "lactitol" in s3:
        return ["lactitol"]
    if "lactulose" in s3:
        return ["lactulose"]
    if "collagen" in s3:
        return ["collagen peptide"]
    if "curcumin" in s3:
        return ["curcumin"]
    if "rose hip" in s3 or "rosehip" in s3:
        return ["rose hip extract"]
    if "soy isoflavone" in s3:
        return ["soy isoflavones"]

    # Reject pure non-drug noise words
    if len(s3) < 3 or s3 in {"water", "warm water", "steam", "steam inhalation", "ice", "rest", "diet", "exercise", "nil", "none"}:
        return []

    results.append(s3)
    return results


def normalise_drug(raw_name: str) -> set[str]:
    """Map free-text predicted drug name to set of canonical lowercase generic ingredients."""
    if not raw_name or not isinstance(raw_name, str):
        return set()
    s = raw_name.lower().strip()
    if not s:
        return set()

    # Check direct brand match on stripped base before splitting
    s_nobrack = re.sub(r"\([^)]*\)", " ", s)
    s_nobrack_clean = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)?\b", " ", s_nobrack)
    s_nobrack_clean = re.sub(r"[-_]+", " ", s_nobrack_clean)
    s_nobrack_clean = " ".join(
        t for t in s_nobrack_clean.split() if t not in {"tab", "tablet", "cap", "capsule", "syp", "syrup", "inj", "gel", "spray", "drops"}
    ).strip()
    if s_nobrack_clean in BRAND_MAP:
        return set(BRAND_MAP[s_nobrack_clean])

    # If parenthetical contains '+' or '/' (generic breakdown of a brand, e.g. "Pan-D (Pantoprazole + Domperidone)"),
    # prefer parsing the parenthetical content if it resolves cleanly!
    paren_match = re.search(r"\(([^)]+)\)", s)
    if paren_match:
        inner = paren_match.group(1).strip()
        # Avoid treating "(sos)", "(twice daily)", "(500mg)" as the drug name
        if not re.fullmatch(r"[\d\s.,mgcMlLIU%/+-]+|(?:sos|prn|od|bd|tds|hs|once|twice|daily|after food|before food|oral|topical)+", inner):
            if any(sep in inner for sep in ("+", "/", "&", ",")):
                s = inner

    # Protect w/v, w/w before splitting on '/'
    s = re.sub(r"\bw\s*/\s*[vw]\b", " ", s)
    s = re.sub(r"\bv\s*/\s*v\b", " ", s)
    # Protect mg/ml, mcg/puff, iu/ml before splitting on '/'
    s = re.sub(r"\b(mg|mcg|ug|g|iu|units?)\s*/\s*(ml|l|g|dose|puff|actuation|drop|5ml)\b", " ", s)

    # Split combinations on '+', '/', '&', ',', ' with ', ' and '
    parts = re.split(r"\s*(?:\+|/|&|,|\bwith\b|\band\b)\s*", s)
    out: set[str] = set()
    for p in parts:
        for clean_ing in _clean_drug_fragment(p):
            if clean_ing:
                out.add(clean_ing)
    return out


# ---------------------------------------------------------------------------
# 2. TEST NORMALISER
# ---------------------------------------------------------------------------

def normalise_test(raw_name: str) -> set[str]:
    """Map free-text predicted test string to canonical test(s) in CANONICAL_TESTS."""
    if not raw_name or not isinstance(raw_name, str):
        return set()
    s = raw_name.lower().strip()
    if not s:
        return set()

    # Exact canonical match fast-path
    if s in CANONICAL_TESTS:
        return {s}

    # Normalise punctuation -> spaces (keep letters/digits)
    norm = re.sub(r"[^a-z0-9]+", " ", s).strip()
    padded = f" {norm} "

    if norm in CANONICAL_TESTS:
        return {norm}

    matched: set[str] = set()

    def has_any(*phrases: str) -> bool:
        for p in phrases:
            if f" {p} " in padded:
                return True
        return False

    # --- Glucose / Diabetes ---
    if has_any("hba1c", "hb a1c", "glycated haemoglobin", "glycated hemoglobin", "glycosylated haemoglobin", "glycosylated hemoglobin", "a1c"):
        matched.add("hba1c")
    if has_any("fbs", "fbg", "fasting blood sugar", "fasting blood glucose", "fasting glucose", "fasting sugar", "fasting plasma glucose", "fpg"):
        matched.add("fasting glucose")
    if has_any("ppbs", "ppbg", "post prandial", "postprandial", "pp blood sugar", "pp sugar", "pp glucose", "2 hr glucose", "ogtt", "gtt", "glucose tolerance", "glucose challenge", "gct"):
        matched.add("post-prandial glucose")
    if has_any("rbs", "rbg", "random blood sugar", "random blood glucose", "random glucose", "random sugar", "grbs", "cbs", "capillary blood glucose", "blood sugar", "blood glucose") and not (
        "fasting glucose" in matched or "post-prandial glucose" in matched
    ):
        matched.add("random glucose")
    if has_any("fasting insulin", "serum insulin", "insulin level", "homa ir", "insulin"):
        matched.add("insulin")

    # --- Haematology / Inflammatory ---
    if has_any("cbc", "complete blood count", "complete haemogram", "complete hemogram", "haemogram", "hemogram", "full blood count", "fbc", "hb", "haemoglobin", "hemoglobin", "platelet count", "platelets", "tlc", "dlc", "pcv", "peripheral smear"):
        matched.add("cbc")
    if has_any("esr", "erythrocyte sedimentation", "sedimentation rate"):
        matched.add("esr")
    if has_any("crp", "c reactive protein", "hs crp", "hscrp"):
        matched.add("crp")
    if has_any("pt inr", "prothrombin time", "inr", "pt"):
        matched.add("pt inr")
    if has_any("aptt", "ptt", "activated partial thromboplastin"):
        matched.add("aptt")
    if has_any("blood group", "abo", "rh typing", "blood grouping", "blood typing", "group and save", "crossmatch", "cross match"):
        matched.add("blood group")
    if has_any("iron studies", "iron profile", "serum iron", "ferritin", "serum ferritin", "tibc", "transferrin"):
        matched.add("iron studies")

    # --- Biochemistry / Organ panels ---
    if has_any("lipid profile", "lipid panel", "lipids", "cholesterol", "triglycerides", "triglyceride", "ldl", "hdl", "vldl", "dyslipidemia panel"):
        matched.add("lipid profile")
    if has_any("lipoprotein", "lipoprotein a", "lp a", "apolipoprotein", "apo a1", "apo b"):
        matched.add("lipoprotein")
    if has_any("lft", "liver function", "hepatic function", "hepatic panel", "sgot", "sgpt", "ast", "alt", "bilirubin", "alkaline phosphatase", "alp", "ggt", "liver profile", "liver enzymes"):
        matched.add("lft")
    if has_any("kft", "rft", "kidney function", "renal function", "renal profile", "renal panel", "kidney profile"):
        matched.add("kft")
    if has_any("creatinine", "serum creatinine", "s creatinine", "sr creatinine", "egfr"):
        matched.add("creatinine")
    if has_any("urea", "blood urea", "bun", "blood urea nitrogen", "serum urea"):
        matched.add("urea")
    if has_any("electrolytes", "electrolyte", "serum electrolytes", "na k", "na k cl", "sodium potassium", "serum sodium", "serum potassium"):
        matched.add("electrolytes")
    if has_any("uric acid", "serum uric acid", "urate"):
        matched.add("uric acid")
    if has_any("calcium", "serum calcium", "ionized calcium", "ionised calcium", "total calcium") and "score" not in padded:
        matched.add("calcium")
    if has_any("homocysteine", "serum homocysteine"):
        matched.add("homocysteine")

    # --- Vitamins / Endocrinology / Hormones ---
    if has_any("vitamin d", "vit d", "25 oh vitamin d", "25 hydroxy vitamin d", "25 oh d", "vitamin d3", "vit d3", "cholecalciferol"):
        matched.add("vitamin d")
    if has_any("vitamin b12", "vit b12", "b12", "cobalamin", "cyanocobalamin", "mecobalamin", "serum b12"):
        matched.add("vitamin b12")
    if has_any("thyroid", "tft", "thyroid profile", "thyroid function", "tsh", "t3", "t4", "ft3", "ft4", "free t3", "free t4", "anti tpo", "tpo"):
        matched.add("thyroid")
    if has_any("prolactin", "serum prolactin", "prl"):
        matched.add("prolactin")
    if has_any("fsh", "lh", "fsh lh", "luteinizing hormone", "follicle stimulating"):
        matched.add("fsh lh")
    if has_any("testosterone", "free testosterone", "total testosterone"):
        matched.add("testosterone")
    if has_any("amh", "anti mullerian", "antimullerian"):
        matched.add("amh")
    if has_any("cortisol", "estradiol", "oestradiol", "e2", "progesterone", "dheas", "dhea s", "pth", "parathyroid hormone", "parathormone", "acth", "growth hormone", "igf 1", "shbg", "17 ohp", "aldosterone"):
        matched.add("hormone other")
    if has_any("upt", "urine pregnancy", "pregnancy test", "beta hcg", "bhcg", "b hcg", "hcg", "serum beta hcg"):
        matched.add("pregnancy test")

    # --- Urine / Stool / Microbiology / Serology ---
    has_urine_cs = has_any("urine culture", "urine c s", "urine cs", "urine c and s", "culture sensitivity urine")
    if has_urine_cs:
        matched.add("urine culture")
    if has_any("urine routine", "urine r m", "urine rm", "urine re", "urine r e", "urinalysis", "urine analysis", "complete urine", "cue", "urine microscopy", "urine examination", "urine dipstick", "urine albumin", "microalbumin", "microalbuminuria", "spot urine", "urine acr", "albumin creatinine ratio", "24 hour urine", "urine protein"):
        matched.add("urine routine")
    elif " urine " in padded and not has_urine_cs and "pregnancy" not in padded:
        matched.add("urine routine")

    if not has_urine_cs and has_any("culture", "blood culture", "pus culture", "sputum culture", "swab culture", "throat swab", "wound swab", "stool culture", "high vaginal swab", "hvs", "c s", "culture and sensitivity", "culture sensitivity"):
        matched.add("culture")

    if has_any("stool", "stool routine", "stool examination", "stool r m", "stool rm", "occult blood", "fecal", "faecal", "calprotectin"):
        matched.add("stool")
    if has_any("semen", "semen analysis", "seminogram", "sperm count", "sperm"):
        matched.add("semen analysis")

    if has_any("hbsag", "hepatitis b", "hep b", "australian antigen"):
        matched.add("hbsag")
    if has_any("hcv", "anti hcv", "hepatitis c", "hep c"):
        matched.add("hcv")
    if has_any("hiv", "hiv 1", "hiv 2", "elisa for hiv", "retroviral"):
        matched.add("hiv")
    if has_any("vdrl", "rpr", "tpha", "syphilis"):
        matched.add("vdrl")
    if has_any("viral markers", "triple h", "pre op serology"):
        matched.update(["hbsag", "hcv", "hiv"])
    if has_any("hpv", "hpv dna", "human papillomavirus"):
        matched.add("hpv")
    if has_any("rheumatoid factor", "ra factor", "rf", "anti ccp", "accp"):
        matched.add("rheumatoid factor")
    if has_any("serology", "dengue", "ns1", "widal", "typhidot", "malaria", "ana", "antinuclear", "aso", "hla b27", "anca", "dsdna", "chikungunya", "leptospira", "scrub typhus", "brucella", "torch", "igg", "igm"):
        matched.add("serology")
    if has_any("allergy", "allergy test", "allergy panel", "skin prick", "ige", "serum ige", "total ige", "allergen"):
        matched.add("allergy test")

    # --- Cardiac / Pulmonary / Neuro / ENT ---
    if has_any("ecg", "ekg", "electrocardiogram", "12 lead"):
        matched.add("ecg")
    if has_any("echo", "2d echo", "echocardiogram", "echocardiography", "tee", "transthoracic"):
        matched.add("echo")
    if has_any("tmt", "treadmill", "stress test", "exercise stress", "stress ecg"):
        matched.add("tmt")
    if has_any("holter", "24 hr ecg", "24 hour ecg", "ambulatory ecg"):
        matched.add("holter")
    if has_any("coronary angiogram", "coronary angiography", "cag", "ct coronary", "ct angiogram", "angiogram", "angiography", "cath"):
        matched.add("coronary angiogram")
    if has_any("troponin", "trop i", "trop t", "hs troponin", "cardiac enzymes", "cpk mb", "ck mb", "nt probnp", "bnp"):
        matched.add("troponin")
    if has_any("abg", "arterial blood gas", "blood gas", "vbg", "venous blood gas"):
        matched.add("blood gas")
    if has_any("pft", "pulmonary function", "spirometry", "lung function", "dlco", "peak flow"):
        matched.add("pft")
    if has_any("audiogram", "audiometry", "pta", "pure tone", "tympanometry", "impedance", "bera", "oae", "hearing test"):
        matched.add("audiogram")
    if has_any("ncv", "ncs", "nerve conduction", "emg", "electromyography"):
        matched.add("nerve conduction")
    if has_any("eeg", "electroencephalogram", "electroencephalography"):
        matched.add("eeg")
    if has_any("dexa", "dxa", "bmd", "bone mineral density", "bone density", "osteoporosis scan"):
        matched.add("dexa")

    # --- Screening / Endoscopy / Pathology ---
    if has_any("mammogram", "mammography", "sono mammography", "sonomammography"):
        matched.add("mammography")
    if has_any("pap smear", "pap test", "cervical smear", "lbc", "liquid based cytology"):
        matched.add("pap smear")
    if has_any("colonoscopy", "sigmoidoscopy", "lower gi endoscopy"):
        matched.add("colonoscopy")
    if has_any("endoscopy", "ugi endoscopy", "ugie", "upper gi endoscopy", "gastroscopy", "esophagogastroduodenoscopy", "ogd", "egd", "nasal endoscopy", "diagnostic nasal endoscopy", "dne", "laryngoscopy", "cystoscopy", "bronchoscopy", "hysteroscopy") and "colonoscopy" not in matched:
        matched.add("endoscopy")
    if has_any("biopsy", "fnac", "fna", "histopathology", "hpe", "cytology") and "liquid based cytology" not in padded:
        matched.add("biopsy")

    # --- Imaging: Doppler ---
    is_doppler = has_any("doppler", "duplex", "venous doppler", "arterial doppler", "carotid doppler", "colour doppler", "color doppler", "penile doppler", "renal doppler")
    if is_doppler:
        matched.add("doppler")

    # --- Imaging: X-Ray ---
    is_xray = has_any("xray", "x ray", "radiograph", "skiagram", "cxr", "kub xray", "orthopantomogram", "opg")
    if is_xray:
        x_added = False
        if has_any("cxr", "chest", "pa view"):
            matched.add("xray chest")
            x_added = True
        if has_any("spine", "cervical", "lumbar", "lumbosacral", "ls spine", "dl spine", "dorsal", "thoracic", "coccyx", "sacroiliac", "c spine", "l spine"):
            matched.add("xray spine")
            x_added = True
        if has_any("knee", "knees", "patella", "skyline"):
            matched.add("xray knee")
            x_added = True
        if has_any("shoulder", "clavicle", "ac joint"):
            matched.add("xray shoulder")
            x_added = True
        if has_any("hip", "hips", "pelvis", "pbh", "pelvis with both hips", "si joint"):
            matched.add("xray hip pelvis")
            x_added = True
        if not x_added:
            matched.add("xray other")

    # --- Imaging: MRI ---
    is_mri = has_any("mri", "magnetic resonance", "mrCP", "mrcp", "mra", "mr angiogram")
    if is_mri:
        m_added = False
        if has_any("brain", "head", "cranial", "pituitary", "iac", "orbit", "sella"):
            matched.add("mri brain")
            m_added = True
        if has_any("spine", "cervical", "lumbar", "lumbosacral", "ls", "dorsal", "thoracic", "whole spine", "c spine", "l spine", "si joint", "sacroiliac"):
            matched.add("mri spine")
            m_added = True
        if has_any("knee", "knees"):
            matched.add("mri knee")
            m_added = True
        if has_any("shoulder"):
            matched.add("mri shoulder")
            m_added = True
        if not m_added:
            matched.add("mri other")

    # --- Imaging: CT ---
    is_ct = has_any("ct", "cect", "ncct", "hrct", "computed tomography", "cat scan", "ct kub", "urography") and "coronary" not in padded and "pet ct" not in padded
    if has_any("pet ct", "pet scan"):
        matched.add("ct other")
    elif is_ct:
        c_added = False
        if has_any("brain", "head", "cranial"):
            matched.add("ct brain")
            c_added = True
        if has_any("chest", "thorax", "hrct", "lung", "pulmonary"):
            matched.add("ct chest")
            c_added = True
        if has_any("abdomen", "abdominal", "pelvis", "kub", "urogram", "urography", "triphasic", "enterography"):
            matched.add("ct abdomen")
            c_added = True
        if not c_added:
            matched.add("ct other")

    # --- Imaging: USG / Ultrasound ---
    is_usg = has_any("usg", "ultrasound", "sonography", "ultrasonography", "scan", "tvs", "transvaginal", "tas", "follicular study", "follicular monitoring", "nt scan", "anomaly scan", "growth scan", "obstetric scan", "fetal wellbeing", "kub", "fibroscan")
    # Guard "scan" false positives when already handled by MRI/CT/DEXA/Echo/PET
    if " scan " in padded and not has_any("usg", "ultrasound", "sonography", "ultrasonography", "tvs", "follicular", "nt scan", "anomaly scan", "growth scan", "obstetric", "tiffa", "fibroscan"):
        if is_mri or is_ct or "dexa" in matched or "ct other" in matched:
            is_usg = False
    if is_usg and not ("mammography" in matched and not has_any("abdomen", "pelvis", "breast", "usg", "ultrasound")):
        u_added = False
        if has_any("abdomen", "whole abdomen", "upper abdomen", "hepatobiliary", "kub", "renal", "kidney", "prostate", "liver", "gallbladder", "fibroscan"):
            matched.add("usg abdomen pelvis")
            u_added = True
        elif has_any("pelvis", "pelvic", "tvs", "transvaginal", "uterus", "ovary", "adnexa", "follicular", "obstetric", "nt scan", "anomaly", "growth scan", "fetal", "pregnancy", "early pregnancy", "dating", "tas"):
            matched.add("usg pelvis")
            u_added = True
        if has_any("breast", "breasts", "axilla", "sonomammography", "sono mammography"):
            matched.add("usg breast")
            u_added = True
        if not u_added and not is_doppler:
            matched.add("usg other")

    return matched & CANONICAL_TESTS


# ---------------------------------------------------------------------------
# 3. PROCEDURE NORMALISER
# ---------------------------------------------------------------------------

def normalise_procedure(raw_name: str) -> set[str]:
    """Map free-text predicted procedure string to canonical procedure(s) in CANONICAL_PROCEDURES."""
    if not raw_name or not isinstance(raw_name, str):
        return set()
    s = raw_name.lower().strip()
    if not s:
        return set()

    if s in CANONICAL_PROCEDURES:
        return {s}

    norm = re.sub(r"[^a-z0-9]+", " ", s).strip()
    padded = f" {norm} "

    if norm in CANONICAL_PROCEDURES:
        return {norm}

    # Ignore pure conservative/physiotherapy/diagnostic non-procedure items
    if any(
        f" {w} " in padded
        for w in ("physiotherapy", "physical therapy", "diet", "lifestyle", "bed rest", "steam inhalation", "sitz bath", "hot fomentation", "cold compress")
    ):
        return set()

    matched: set[str] = set()

    def has_any(*phrases: str) -> bool:
        for p in phrases:
            if f" {p} " in padded:
                return True
        return False

    # --- Orthopaedic ---
    if has_any("tkr", "tka", "ukr", "knee replacement", "total knee", "partial knee", "unicondylar knee", "knee arthroplasty"):
        matched.add("knee replacement")
    if has_any("thr", "tha", "hip replacement", "total hip", "hemiarthroplasty", "bipolar hip", "hip arthroplasty"):
        matched.add("hip replacement")
    if has_any("acl", "anterior cruciate", "pcl", "cruciate ligament", "acl reconstruction", "ligament reconstruction") and "shoulder" not in padded:
        matched.add("acl reconstruction")
    if has_any("knee arthroscopy", "meniscectomy", "meniscal repair", "meniscus repair", "meniscus surgery", "arthroscopic knee") or (
        "arthroscopy" in padded and "knee" in padded
    ):
        matched.add("knee arthroscopy")
    if has_any("shoulder arthroscopy", "rotator cuff", "bankart", "slap repair", "subacromial", "arthroscopic shoulder") or (
        "arthroscopy" in padded and "shoulder" in padded
    ):
        matched.add("shoulder arthroscopy")
    if has_any("spine surgery", "discectomy", "microdiscectomy", "laminectomy", "spinal fusion", "tlif", "plif", "acdf", "vertebroplasty", "kyphoplasty", "spinal decompression", "cervical decompression", "lumbar decompression", "spine fixation"):
        matched.add("spine surgery")
    if has_any("orif", "crif", "fracture fixation", "fracture reduction", "internal fixation", "external fixation", "intramedullary nail", "nailing", "plating", "k wire", "tension band", " fracture surgery", "cast application", "plaster"):
        matched.add("fracture fixation")
    if has_any("carpal tunnel", "trigger finger", "de quervain", "dupuytren", "ganglion excision wrist", "hand surgery", "tendon repair hand", "finger surgery", "wrist arthroscopy"):
        matched.add("hand surgery")

    # --- Injections / Blocks ---
    if has_any("intra articular", "intraarticular", "steroid injection", "prp injection", "platelet rich plasma", "viscosupplementation", "hyaluronic acid injection", "epidural injection", "epidural steroid", "nerve block", "root block", "selective nerve root", "snrb", "facet block", "trigger point injection", "local infiltration", "kenacort injection", "joint injection", "intralesional"):
        matched.add("injection or block")

    # --- General / GI Surgery ---
    if has_any("hernia", "hernioplasty", "herniorrhaphy", "mesh repair", "tep", "tapp", "inguinal hernia", "umbilical hernia", "incisional hernia", "ventral hernia", "hiatus hernia", "fundoplication"):
        matched.add("hernia repair")
    if has_any("cholecystectomy", "lap chole", "laparoscopic cholecystectomy", "gallbladder surgery", "gall bladder surgery", "gb surgery"):
        matched.add("cholecystectomy")
    if has_any("appendectomy", "appendicectomy", "lap appendectomy", "appendix surgery"):
        matched.add("appendectomy")
    if has_any("hemorrhoidectomy", "haemorrhoidectomy", "piles surgery", "stapler hemorrhoidopexy", "mipH", "miph", "laser piles", "fissurectomy", "lateral internal sphincterotomy", "lis", "fistulotomy", "fistulectomy", "vaaft", "lift procedure", "pilonidal", "anorectal", "perianal abscess"):
        matched.add("anorectal surgery")

    # --- Gynaecology / Obstetrics ---
    if has_any("hysterectomy", "tlh", "tah", "vh", "lavh", "ndvh", "uterus removal"):
        matched.add("hysterectomy")
    if has_any("caesarean", "cesarean", "lscs", "c section", "normal delivery", "vaginal delivery", "induction of labour", "induction of labor", "delivery"):
        matched.add("caesarean or delivery")
    if has_any("myomectomy", "d and c", "d c", "dilatation and curettage", "dilation and curettage", "mtp", "suction evacuation", "operative hysteroscopy", "hysteroscopic", "polypectomy uterine", "endometrial polyp", "ovarian cystectomy", "laparoscopic cystectomy", "oophorectomy", "salpingectomy", "tubal ligation", "tubectomy", "cerclage", "colposcopy", "leep", "lletz", "cryotherapy cervix", "bartholin", "iud insertion", "mirena insertion", "copper t", "iuCD", "iucd", "embryo transfer", "ovum pick up", "opu", "iui", "ivf procedure") and "hysterectomy" not in matched:
        matched.add("gynaec procedure")

    # --- ENT / Head & Neck ---
    if has_any("septoplasty", "fess", "functional endoscopic sinus", "sinus surgery", "turbinate", "turbinoplasty", "rhinoplasty", "nasal polyp", "polypectomy nasal", "ent nasal", "adenoidectomy", "adenotonsillectomy"):
        matched.add("ent nasal surgery")
        if has_any("tonsillectomy", "adenotonsillectomy", "tonsils"):
            matched.add("tonsillectomy")
    elif has_any("tonsillectomy", "tonsils surgery", "coblation tonsillectomy"):
        matched.add("tonsillectomy")
    if has_any("tympanoplasty", "myringoplasty", "myringotomy", "grommet", "mastoidectomy", "stapedectomy", "ear surgery", "cochlear implant", "wax removal", "ear syringing", "aural toilet"):
        matched.add("ear surgery")
    if has_any("thyroidectomy", "hemithyroidectomy", "parotidectomy", "submandibular", "neck dissection", "thyroglossal", "branchial", "parathyroidectomy", "salivary gland", "lymph node excision neck", "microlaryngeal", "mls", "vocal cord surgery"):
        matched.add("neck or gland surgery")

    # --- Urology ---
    if has_any("ursl", "urs", "rirs", "pcnl", "eswl", "lithotripsy", "dj stent", "stent removal", "cystolitholapaxy", "stone surgery", "kidney stone surgery", "ureteroscopy", "laser stone"):
        matched.add("stone surgery")
    if has_any("turp", "holep", "prostatectomy", "prostate surgery", "bph surgery", "reZum", "rezum", "urolift"):
        matched.add("prostate surgery")
    if has_any("circumcision", "zsr circumcision", "stapler circumcision", "frenuloplasty", "preputioplasty"):
        matched.add("circumcision")
    if has_any("hydrocele", "hydrocelectomy", "varicocele", "varicocelectomy", "jaboulay", "spermatocele", "orchidopexy", "orchiectomy"):
        matched.add("hydrocele varicocele")

    # --- Vascular / Cardiac / Renal ---
    if has_any("varicose vein", "evlt", "evla", "rfa varicose", "radiofrequency ablation vein", "glue embolization", "sclerotherapy", "vein stripping", "phlebectomy"):
        matched.add("varicose vein procedure")
    if has_any("angioplasty", "ptca", "pci", "stenting coronary", "cabg", "bypass surgery", "pacemaker", "icd implantation", "tavi", "tavr", "valve replacement", "asd closure", "ep study", "ablation cardiac", "cardiac surgery", "cardiac intervention"):
        matched.add("cardiac intervention")
    if has_any("dialysis", "haemodialysis", "hemodialysis", "peritoneal dialysis", "av fistula"):
        matched.add("dialysis")

    # --- Eye / Dental / Derm / Minor Surgery / Biopsy ---
    if has_any("cataract", "phaco", "phacoemulsification", "iol", "lasik", "prk", "trabeculectomy", "glaucoma surgery", "vitrectomy", "intravitreal", "pterygium", "chalazion", "squint surgery", "dcr", "yag capsulotomy", "retinal laser", "eye surgery"):
        matched.add("eye surgery")
    if has_any("tooth extraction", "wisdom tooth", "disimpaction", "rct", "root canal", "dental implant", "scaling", "curettage dental", "crown", "dental", "gingivectomy", "flap surgery dental", "apicoectomy"):
        matched.add("dental procedure")
    if has_any("chemical peel", "laser hair", "laser toning", "hydrafacial", "microneedling", "botox", "filler", "cautery", "electrocautery", "radiofrequency cautery", "rf cautery", "cryotherapy", "wart removal", "skin tag", "mole removal", "scar revision", "hair transplant", "prp hair", "vitiligo surgery", "dermabrasion", "cosmetic"):
        matched.add("derm cosmetic procedure")
    if has_any("incision and drainage", "i and d", "i d", "abscess drainage", "excision", "lipoma", "sebaceous cyst", "epidermoid cyst", "dermoid cyst", "fibroadenoma", "lumpectomy", "mastectomy", "corn excision", "ingrown toenail", "nail avulsion", "matricectomy", "debridement", "wound suturing", "suturing", "pleural tap", "ascitic tap", "paracentesis", "thoracentesis", "cyst excision", "swelling excision") and not (
        matched & {"gynaec procedure", "anorectal surgery", "neck or gland surgery", "hand surgery"}
    ):
        matched.add("excision or drainage")
    if has_any("biopsy", "fnac", "fna", "fine needle aspiration", "core needle", "trucut", "punch biopsy", "excisional biopsy", "bone marrow"):
        matched.add("biopsy or fna")

    # --- Fallback laparoscopic / ortho ---
    if not matched:
        if has_any("laparoscopy", "diagnostic laparoscopy", "laparoscopic", "bariatric", "sleeve gastrectomy", "colectomy", "gastrectomy", "splenectomy", "adhesiolysis"):
            matched.add("laparoscopic surgery other")
        elif has_any("arthroscopy", "arthroplasty", "osteotomy", "arthrodesis", "implant removal", "hardware removal", "decompression", "tendon", "ligament", "bunion", "hallux", "ankle surgery", "elbow surgery", "foot surgery", "orthopaedic surgery", "orthopedic surgery"):
            matched.add("ortho other")

    return matched & CANONICAL_PROCEDURES


# ---------------------------------------------------------------------------
# 4. REFERRAL NORMALISER
# ---------------------------------------------------------------------------

REFERRAL_PATTERNS: list[tuple[tuple[str, ...], str]] = [
    (("physiotherap", "physio", "physical therap", "pmr", "rehab"), "physiotherapy"),
    (("ivf", "reproductive", "fertility", "infertility", "art clinic"), "ivf reproductive medicine"),
    (("gynaec", "gynec", "obstetric", "obg", "ob gyn", "obgyn", "maternal fetal", "fetal medicine"), "gynaecology"),
    (("ortho", "bone", "joint replacement surgeon", "spine surgeon"), "orthopaedics"),
    (("ent", "otorhino", "otolaryng", "ear nose throat", "head and neck", "audiolog", "speech therap"), "ent"),
    (("anaesthe", "anesthe", "pac", "pre anaesthetic", "pre anesthetic", "pain clinic", "pain management", "pain specialist"), "anaesthesia"),
    (("pulmon", "chest", "respirat", "sleep medicine", "tb chest"), "pulmonology"),
    (("urolog", "androlog"), "urology"),
    (("gastro", "hepatol", "gi medicine", "medical gastro"), "gastroenterology"),
    (("surgical gastro", "gi surg", "bariatric", "colorectal", "proctolog", "general surg", "laparoscopic surg", "breast surg"), "general surgery"),
    (("dermat", "skin", "venereol", "cosmetol", "tricholog"), "dermatology"),
    (("diabetol", "diabetes clinic", "diabetic clinic"), "diabetology"),
    (("endocrin", "thyroid clinic", "hormone"), "endocrinology"),
    (("psychiatr", "mental health", "deaddiction"), "psychiatry"),
    (("psycholog", "counsel", "psychotherap", "cognitive behav", "cbt"), "psychology"),
    (("rheumat", "immunol"), "rheumatology"),
    (("diet", "nutrition"), "dietetics"),
    (("genetic",), "genetics"),
    (("cardio", "heart", "electrophysiol"), "cardiology"),
    (("cardiothoracic", "ctvs", "cardiac surg"), "cardiothoracic surgery"),
    (("neurosurg", "brain surg"), "neurosurgery"),
    (("neurolog", "neuro", "stroke clinic", "epilepsy"), "neurology"),
    (("nephrol", "renal", "kidney"), "nephrology"),
    (("ophthalm", "eye", "retina", "cornea", "glaucoma", "optometr", "oculoplast"), "ophthalmology"),
    (("dent", "oral", "maxillofac", "orthodont", "endodont", "periodont", "prosthodont"), "dentistry"),
    (("oncol", "cancer", "chemotherap", "radiation", "radiotherap", "surgical oncol", "medical oncol"), "oncology"),
    (("paediatr", "pediatr", "neonat", "child"), "paediatrics"),
    (("haematol", "hematol"), "haematology"),
    (("vascular",), "vascular surgery"),
    (("plastic", "reconstructive"), "plastic surgery"),
    (("radiol", "interventional radiol"), "radiology"),
    (("infectious",), "infectious diseases"),
    (("geriatr",), "geriatrics"),
    (("palliative",), "palliative care"),
    (("podiatr", "foot care", "diabetic foot"), "podiatry"),
    (("internal medicine", "general medicine", "general physician", "physician", "md medicine", "medicine", "medical specialist", "family medicine", "gp"), "internal medicine"),
    (("surgeon", "surgery"), "general surgery"),
]


def normalise_referral(raw_name: str) -> set[str]:
    """Map free-text predicted referral string to canonical lowercase specialty name(s)."""
    if not raw_name or not isinstance(raw_name, str):
        return set()
    s = raw_name.lower().strip()
    if not s:
        return set()

    # Strip boilerplate prefixes/suffixes
    s = re.sub(r"[^a-z0-9/+&,]+", " ", s).strip()
    parts = re.split(r"\s*(?:\+|/|&|,|\band\b)\s*", s)

    out: set[str] = set()
    for part in parts:
        p = re.sub(
            r"\b(?:referral|refer|referred|to|consult|consultation|opinion|review|evaluation|clearance|fitness|department|dept|of|clinic|specialist|doctor|dr|senior|consultant|super)\b",
            " ",
            part,
        )
        p = re.sub(r"\s+", " ", p).strip()
        if not p:
            continue

        padded = f" {p} "
        matched_one = False
        # Special disambiguation: neurosurgery vs neurology, cardiothoracic vs cardiology, surgical gastro vs gastro
        if "neurosurg" in p or ("neuro" in p and "surg" in p):
            out.add("neurosurgery")
            matched_one = True
        elif "cardiothoracic" in p or "ctvs" in p or ("cardiac" in p and "surg" in p):
            out.add("cardiothoracic surgery")
            matched_one = True
        elif "paediatric surg" in p or "pediatric surg" in p:
            out.add("paediatric surgery")
            matched_one = True
        else:
            for prefixes, canon in REFERRAL_PATTERNS:
                for pref in prefixes:
                    if " " in pref:
                        if pref in p:
                            out.add(canon)
                            matched_one = True
                            break
                    else:
                        # Word-prefix match
                        if any(tok.startswith(pref) for tok in padded.split()):
                            out.add(canon)
                            matched_one = True
                            break
                if matched_one:
                    break

        if not matched_one and len(p) >= 3 and p not in {"none", "nil", "na", "n a", "followup", "follow up"}:
            out.add(p)

    return out


# ---------------------------------------------------------------------------
# Prediction parsing & Majority-vote aggregation
# ---------------------------------------------------------------------------

def clamp_prob(val) -> float:
    """Parse numeric probability and clamp to [0.0, 1.0]; return 0.0 on invalid/non-numeric."""
    if isinstance(val, bool) or val is None:
        return 0.0
    if isinstance(val, (int, float)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return 0.0
        return max(0.0, min(1.0, f))
    if isinstance(val, str):
        try:
            f = float(val.strip())
            if math.isnan(f) or math.isinf(f):
                return 0.0
            return max(0.0, min(1.0, f))
        except ValueError:
            return 0.0
    return 0.0


def extract_category_probs(items, normaliser_fn) -> dict[str, float]:
    """Build key -> max(probability) dict from list of {'name': str, 'probability': number}."""
    res: dict[str, float] = {}
    if not isinstance(items, list):
        return res
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        prob = clamp_prob(item.get("probability", 0.0))
        keys = normaliser_fn(name)
        for k in keys:
            if k not in IGNORE_T0:
                if prob > res.get(k, 0.0):
                    res[k] = prob
    return res


def parse_run_file(filepath: str):
    """
    Load one run file.
    Returns None if file missing, unreadable, or ok is not True.
    Otherwise returns dict with category -> (dict key->prob) and 'admission' -> float.
    """
    if not os.path.isfile(filepath):
        return None
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return None

    if not isinstance(d, dict) or d.get("ok") is not True:
        return None

    parsed = d.get("parsed")
    if not isinstance(parsed, dict):
        plan = {}
    else:
        plan = parsed.get("predicted_plan")
        if not isinstance(plan, dict):
            plan = {}

    adm_obj = plan.get("admission_advised")
    adm_prob = clamp_prob(adm_obj.get("probability", 0.0)) if isinstance(adm_obj, dict) else 0.0

    return {
        "drug": extract_category_probs(plan.get("drugs"), normalise_drug),
        "test": extract_category_probs(plan.get("tests"), normalise_test),
        "procedure": extract_category_probs(plan.get("procedures"), normalise_procedure),
        "referral": extract_category_probs(plan.get("referrals"), normalise_referral),
        "admission": adm_prob,
    }


def predict_consult_engine(engine: str, uid: str) -> dict[str, set[str]]:
    """Aggregate runs 1..3 via strict majority vote of ok=True runs at probability >= 0.30."""
    valid_runs = []
    for k in RUNS:
        fp = os.path.join(OUTPUTS_DIR, engine, f"run{k}", f"{uid}.json")
        run_data = parse_run_file(fp)
        if run_data is not None:
            valid_runs.append(run_data)

    n = len(valid_runs)
    preds: dict[str, set[str]] = {
        "drug": set(),
        "test": set(),
        "procedure": set(),
        "referral": set(),
        "admission": set(),
    }
    if n == 0:
        return preds

    for cat in ("drug", "test", "procedure", "referral"):
        counts: dict[str, int] = {}
        for r in valid_runs:
            for key, prob in r[cat].items():
                if prob >= PROB_THRESHOLD:
                    counts[key] = counts.get(key, 0) + 1
        preds[cat] = {key for key, cnt in counts.items() if cnt * 2 > n}

    adm_cnt = sum(1 for r in valid_runs if r["admission"] >= PROB_THRESHOLD)
    if adm_cnt * 2 > n:
        preds["admission"] = {"adm"}

    return preds


# ---------------------------------------------------------------------------
# Reference loading, Consult selection, and Micro-F1 computation
# ---------------------------------------------------------------------------

def load_outcomes(path: str) -> dict[str, dict[str, set[str]]]:
    """Load T0 ground truth sets keyed by consult_uid."""
    refs: dict[str, dict[str, set[str]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            uid = row.get("consult_uid")
            t0 = row.get("T0")
            if not uid or not isinstance(t0, dict):
                continue

            truth: dict[str, set[str]] = {}
            for cat in ("drug", "test", "procedure", "referral"):
                raw_list = t0.get(cat) or []
                truth[cat] = {
                    x.strip().lower()
                    for x in raw_list
                    if isinstance(x, str) and x.strip() and x.strip().lower() not in IGNORE_T0
                }
            truth["admission"] = {"adm"} if bool(t0.get("admission", False)) else set()
            refs[uid] = truth
    return refs


def engine_uids_with_files(engine: str) -> set[str]:
    """Return consult_uids for which at least one run<k>/<consult_uid>.json file exists."""
    uids: set[str] = set()
    eng_dir = os.path.join(OUTPUTS_DIR, engine)
    for k in RUNS:
        run_dir = os.path.join(eng_dir, f"run{k}")
        if not os.path.isdir(run_dir):
            continue
        for fname in os.listdir(run_dir):
            if fname.endswith(".json"):
                uids.add(fname[:-5])
    return uids


def micro_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def main() -> None:
    refs = load_outcomes(OUTCOMES_PATH)

    # Consults where a prediction file exists for EACH of mini, mini_ctc_base, ft_v2_nohint AND in outcomes.jsonl
    eligible_uids = set(refs.keys())
    for req_eng in REQUIRED_ENGINES:
        eligible_uids &= engine_uids_with_files(req_eng)

    scored_uids = sorted(eligible_uids)
    categories = ("drug", "test", "procedure", "referral", "admission")

    engines_out = {}
    for eng in ENGINES:
        totals = {cat: [0, 0, 0] for cat in categories}  # [tp, fp, fn]
        for uid in scored_uids:
            truth = refs[uid]
            pred = predict_consult_engine(eng, uid)
            for cat in categories:
                t_set = truth[cat]
                p_set = pred[cat]
                totals[cat][0] += len(t_set & p_set)
                totals[cat][1] += len(p_set - t_set)
                totals[cat][2] += len(t_set - p_set)

        cat_f1 = {cat: micro_f1(*totals[cat]) for cat in categories}
        headline = (
            cat_f1["drug"] + cat_f1["test"] + cat_f1["procedure"] + cat_f1["referral"]
        ) / 4.0

        engines_out[eng] = {
            "drug": round(cat_f1["drug"], 4),
            "test": round(cat_f1["test"], 4),
            "procedure": round(cat_f1["procedure"], 4),
            "referral": round(cat_f1["referral"], 4),
            "admission": round(cat_f1["admission"], 4),
            "headline": round(headline, 4),
        }

    result = {
        "n_consults": len(scored_uids),
        "engines": engines_out,
    }
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
