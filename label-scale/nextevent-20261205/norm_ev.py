"""Normalisers shared by outcomes, history, interpreter output and the scorer. Frozen with REPORT.md."""
import re,json,os,html
FORMWORDS=set("tab tabs tablet tablets cap caps capsule capsules syp syrup inj injection cream gel oint ointment drops drop spray sachet powder sr xr er cr forte plus oral solution suspension lotion roll on ointment lozenges lozenge infusion inhaler respules rotacap transcaps liquid paint mouthwash gargle soap shampoo emulsion patch pellets dry sachets".split())
SYN={"acetaminophen":"paracetamol","paracetamol 500":"paracetamol","vitamin d3":"cholecalciferol","vit d3":"cholecalciferol","vitamin d":"cholecalciferol","cholecalciferol vitamin d3":"cholecalciferol","vitamin b12":"methylcobalamin","mecobalamin":"methylcobalamin","cyanocobalamin":"methylcobalamin","diclo":"diclofenac","diclofenac sodium":"diclofenac","diclofenac diethylamine":"diclofenac","pantoprazole sodium":"pantoprazole","esomeprazole magnesium":"esomeprazole","montelukast sodium":"montelukast","levocetirizine dihydrochloride":"levocetirizine","amoxicillin trihydrate":"amoxicillin","clavulanate potassium":"clavulanic acid","potassium clavulanate":"clavulanic acid","rabeprazole sodium":"rabeprazole","metformin hydrochloride":"metformin","metformin hcl":"metformin","atorvastatin calcium":"atorvastatin","rosuvastatin calcium":"rosuvastatin","paracetamol acetaminophen":"paracetamol","calcium carbonate":"calcium","calcium citrate":"calcium","vitamin c":"ascorbic acid"}
def strip_html(t): return html.unescape(re.sub(r"<[^>]+>"," ",t or "")).replace("\xa0"," ")
def norm(s): return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9 +]"," ",(s or "").lower())).strip()
def _clean(s):
    s=(s or "").lower()
    s=re.sub(r"\(.*?\)"," ",s)
    s=re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|gm|g|ml|iu|%|units?|mu|ug|s)\b"," ",s)
    s=re.sub(r"[^a-z0-9\s\-]"," ",s)
    ws=[w for w in s.split() if w not in FORMWORDS and not re.fullmatch(r"[\d\-]+",w)]
    c=" ".join(ws).strip()
    return SYN.get(c,c)
def drug_components(generic,brand="",bmap=None):
    g=(generic or "").strip()
    if not g and brand:
        b=_clean(brand)
        g=bmap[b] if (bmap and b in bmap) else brand
    out=[]
    for x in re.split(r"\s*(?:\+|/|,| and | with )\s*",g.lower()):
        c=_clean(x)
        if c and len(c)>=3 and c not in ("na","nil","none") and not re.search(r"name not stated|not stated|unclear|tablet|medicine",c): out.append(c)
    return sorted(set(out))
CONSUMABLE=re.compile(r"syringe|glove|dressing|cannula|underpad|pad\b|tegaderm|mask|bandage|sanitizer|tape|catheter|needle|swab|gauze|cotton|blade|suture|drape|gown|mop|kit\b|set\b|bag\b|tube\b|plaster|strip|lancet|thermometer|diaper|wipes|sodium chloride|ringer|dextrose|normal saline|water for inj|stocking|belt|brace|collar|splint|crepe|walker|cane|crutch",re.I)
FORM=re.compile(r"tablet|capsule|syrup|injection|cream|gel|ointment|drops|suspension|lotion|spray|powder|solution|inhaler|respule|lozenge|sachet|\btab\b|\bcap\b|\binj\b|\bsyp\b|\bsusp\b|rotacap|mouthwash|paint|oil|shampoo|soap|patch",re.I)
def pharm_name_components(name,bmap=None):
    n=(name or "")
    if CONSUMABLE.search(n) or not FORM.search(n): return []
    first=n.split("-")[0]
    comps=drug_components(first,"",bmap)
    if not comps: comps=drug_components("",n,bmap)
    return comps
TESTS=[
("fasting glucose",r"fasting (blood )?(glucose|sugar)|\bfbs\b|\bfbg\b"),
("post-prandial glucose",r"post ?prandial|\bppbs\b|\bppg\b|\bpp blood"),
("random glucose",r"random blood|\brbs\b|\bgrbs\b|random glucose"),
("hba1c",r"hba1c|glycosylated|glycated"),
("cbc",r"\bcbc\b|complete blood count|complete blood profile|haemogram|hemogram|blood picture"),
("esr",r"\besr\b|erythrocyte sed"),
("crp",r"\bcrp\b|c-?reactive"),
("lipid profile",r"lipid|cholesterol"),
("lipoprotein",r"lipoprotein|lp ?\(a\)|apo ?lipo|apo ?b|apo ?a1"),
("lft",r"liver function|\blft\b|\bsgot\b|\bsgpt\b|bilirubin"),
("kft",r"kidney function|renal function|\bkft\b|\brft\b"),
("creatinine",r"creatinine"),
("urea",r"\burea\b|\bbun\b"),
("electrolytes",r"electrolyte|serum sodium|serum potassium"),
("thyroid",r"thyroid|\btsh\b|\bt3\b|\bt4\b|\bft4\b|\bft3\b"),
("vitamin d",r"vitamin d|25-?oh|vit d"),
("vitamin b12",r"b12|cobalamin"),
("calcium",r"\bcalcium\b(?! score)"),
("uric acid",r"uric acid"),
("urine routine",r"urine routine|urine r/?e|complete urine|urine analysis|urine examination|urine \(cue\)|\bcue\b"),
("urine culture",r"culture.*urine|urine.*culture"),
("culture",r"culture"),
("ecg",r"\becg\b|electrocardio"),
("echo",r"echo"),
("tmt",r"tread ?mill|\btmt\b|stress test"),
("holter",r"holter|\babpm\b"),
("coronary angiogram",r"coronary angio|angiogram|calcium score|ct coronary"),
("xray chest",r"x-?ray.*chest|chest.*x-?ray|\bcxr\b"),
("xray spine",r"x-?ray.*(spine|cervical|lumbar|ls |cs |dorsal|sacr)"),
("xray knee",r"x-?ray.*knee"),
("xray shoulder",r"x-?ray.*shoulder"),
("xray hip pelvis",r"x-?ray.*(hip|pelvis)"),
("xray other",r"x-?ray|radiograph"),
("mri brain",r"mri.*(brain|head|pituitary|orbit)"),
("mri spine",r"mri.*(spine|cervical|lumbar|\bls\b|\bcs\b|dorsal|whole spine)"),
("mri knee",r"mri.*knee"),
("mri shoulder",r"mri.*shoulder"),
("mri other",r"\bmri\b|magnetic resonance"),
("ct brain",r"c\.? ?t\.?.*(brain|head)"),
("ct chest",r"c\.? ?t\.?.*(chest|hrct|thorax)|hrct"),
("ct abdomen",r"c\.? ?t\.?.*(abdomen|kub|pelvis)"),
("ct other",r"\bct\b|c t scan|computed tomography"),
("usg abdomen pelvis",r"(usg|ultrasound|sonograph|u/?s).*(abdomen|kub|whole abd|hepato|liver|renal|kidney|gall)"),
("usg pelvis",r"(usg|ultrasound|sonograph|tvs).*(pelvi|uterus|tvs|ovar|obstet|early pregnancy|nt scan)|early pregnancy|\btvs\b"),
("usg breast",r"(usg|ultrasound).*breast"),
("usg other",r"\busg\b|ultrasound|sonograph|\bu/?s\b"),
("doppler",r"doppler|duplex"),
("mammography",r"mammo"),
("pap smear",r"pap smear|cytology|\bpap\b"),
("endoscopy",r"endoscop|gastroscop|\begd\b|\bogd\b"),
("colonoscopy",r"colonoscop"),
("prolactin",r"prolactin"),
("fsh lh",r"\bfsh\b|\blh\b|follicle stim|luteinizing"),
("testosterone",r"testosterone"),
("amh",r"mullerian|\bamh\b"),
("insulin",r"insulin"),
("hbsag",r"hbsag|hepatitis b"),
("hcv",r"\bhcv\b|hepatitis c"),
("hiv",r"\bhiv\b"),
("vdrl",r"vdrl|\brpr\b|syphilis"),
("pt inr",r"prothrombin|\bpt test\b|\binr\b|\bpt\b"),
("aptt",r"aptt|thromboplast"),
("troponin",r"troponin"),
("blood gas",r"blood gas|\babg\b"),
("serology",r"serology|dengue|widal|typhi|malaria|\bns1\b"),
("stool",r"stool|calprotectin|occult blood"),
("semen analysis",r"semen"),
("audiogram",r"audiogram|audiometry|\bbera\b|impedance|tympanometry"),
("nerve conduction",r"\bncv\b|nerve conduction|\bemg\b"),
("eeg",r"\beeg\b"),
("dexa",r"dexa|bone density|\bbmd\b"),
("iron studies",r"iron|ferritin|\btibc\b"),
("pregnancy test",r"pregnancy test|beta ?hcg|\bhcg\b|\bupt\b"),
("blood group",r"blood group"),
("rheumatoid factor",r"ra factor|rheumatoid|anti ?ccp|\bana\b"),
("pft",r"\bpft\b|spirometr|pulmonary function"),
("biopsy",r"biopsy|histopath|\bfnac\b"),
("allergy test",r"allergy|ige\b"),
("homocysteine",r"homocysteine"),
("hormone other",r"cortisol|dheas|estradiol|progesterone|\bpth\b|parathyroid"),
("hpv",r"\bhpv\b"),
]
TESTS=[(n,re.compile(r,re.I)) for n,r in TESTS]
TEST_NAMES=[n for n,_ in TESTS]+["other test"]
def test_canon(name):
    n=(name or "").strip()
    if not n: return None
    for c,rx in TESTS:
        if rx.search(n): return c
    return "other test"
PROCS=[
("knee replacement",r"knee replacement|\btkr\b|knee arthroplasty|unicompartmental"),
("hip replacement",r"hip replacement|\bthr\b|hip arthroplasty|hemiarthroplasty"),
("acl reconstruction",r"\bacl\b|cruciate|ligament recon"),
("knee arthroscopy",r"arthroscop.*(knee|menisc)|menisc(ectomy|al|us)|knee arthroscopy"),
("shoulder arthroscopy",r"arthroscop.*(shoulder|slap|rotator|acromial|capsular|bankart)|rotator cuff|\bslap\b|bankart|subacromial"),
("spine surgery",r"discectomy|laminectomy|laminotomy|spinal fusion|\btlif\b|\bplif\b|spine surg|decompression.*(lumbar|spine)|vertebroplasty|kyphoplasty|\bacdf\b|foraminotomy"),
("fracture fixation",r"\borif\b|fixation|nailing|plating|\bcrif\b|k-?wire|fracture"),
("hand surgery",r"carpal tunnel|trigger finger|tendon repair|dequervain|de quervain|ganglion|dupuytren|hand surg"),
("hernia repair",r"hernia|hernioplasty|herniorrhaphy"),
("cholecystectomy",r"cholecystectomy|gall ?bladder"),
("appendectomy",r"appendic|appendectomy|appendicectomy"),
("anorectal surgery",r"haemorrhoid|hemorrhoid|piles|fissure|fistul|sphincterotomy|pilonidal|stapler|anal|perianal|\beua\b"),
("hysterectomy",r"hysterectomy"),
("caesarean or delivery",r"lscs|caesarean|cesarean|delivery|\bnvd\b"),
("gynaec procedure",r"hysteroscop|\bd ?& ?c\b|dilat|myomectomy|ovarian cyst|cystectomy|mirena|adhesiolysis|endometri|salping|cerclage|colposcop|leep|conization|bartholin|vaginal|prolapse|tubectomy|tubal"),
("ent nasal surgery",r"septoplasty|turbinoplasty|\bfess\b|turbinectomy|polypectomy|sinus|adenoid|conchoplasty|rhinoplasty|nasal"),
("tonsillectomy",r"tonsil"),
("ear surgery",r"tympanoplasty|myringotomy|grommet|mastoid|ear surg|ossicul|stapedotomy"),
("neck or gland surgery",r"thyroid|parotid|submandibular|neck dissection|gland excision|thyroidectomy|lymph node"),
("stone surgery",r"lithotripsy|\bpcnl\b|\burs\b|ureteroscop|ureterolysis|\brirs\b|dj stent|stone|nephrolith"),
("prostate surgery",r"\bturp\b|prostat|\bhola\b|enucleation|bladder neck"),
("circumcision",r"circumcis|frenulo|phimosis"),
("hydrocele varicocele",r"hydrocele|varicocele|orchid|vasectomy|testis|testicular"),
("varicose vein procedure",r"varicose|\bevlt\b|sclerotherapy|\bvein\b|avulsion"),
("excision or drainage",r"excision|lipoma|sebaceous|\bcyst\b|lump|abscess|incision|drainage|\bi ?& ?d\b|debridement|wound|nail|cautery"),
("laparoscopic surgery other",r"laparoscop|\blap\b|bariatric|sleeve|gastrectomy|fundoplication"),
("cardiac intervention",r"angioplasty|\bptca\b|stent|\bcabg\b|pacemaker|\bicd\b|valve|ablation|\bpci\b"),
("injection or block",r"injection|\bprp\b|steroid|nerve block|epidural|infiltration|facet|viscosupplement|hyaluron|botox|botulinum|aspiration|arthrocentesis|mesotherapy"),
("derm cosmetic procedure",r"laser|hair|peel|wart|skin|scar|keloid|vitiligo|acne|mole|dermabrasion|filler"),
("dialysis",r"dialysis|\bcrrt\b"),
("eye surgery",r"cataract|phaco|lasik|retina|glaucoma|pterygium|squint"),
("dental procedure",r"dental|root canal|extraction|scaling"),
("biopsy or fna",r"biops|\bfnac?\b"),
("ortho other",r"amputation|osteotomy|bone graft|tendon|ligament|bursectomy|synovectomy|release|manipulation"),
]
PROCS=[(n,re.compile(r,re.I)) for n,r in PROCS]
PROC_NAMES=[n for n,_ in PROCS]+["other surgery"]
NONPROC=re.compile(r"operation theatre|^ot charges|anaesth|anesth|surgeon fee|surgeon charges|assistant|consumable|implant|^ot |theatre|visiting|professional|nursing|monitor|equipment|recovery|oxygen|dressing|fee$|charges?$",re.I)
def proc_class(name):
    n=(name or "").strip()
    if not n or NONPROC.search(n): return None
    if re.search(r"^(endoscopy|colonoscopy|upper gi endoscopy|egd)( full)?$",n.strip(),re.I): return None
    for c,rx in PROCS:
        if rx.search(n): return c
    return "other surgery"
def classify(name):
    """-> ('proc',cls) | ('test',cls) | None"""
    p=proc_class(name)
    if p: return ("proc",p)
    t=test_canon(name)
    if t and t!="other test": return ("test",t)
    return None
def spec_norm(name):
    n=norm(name or "")
    m={"obstetrics and gynaecology ob gyn":"gynaecology","general physician":"internal medicine","orthopedics":"orthopaedics","ear nose and throat":"ent","dietetics and nutrition":"dietetics","cardiology interventional":"cardiology","cardiology non interventional":"cardiology","medical gastroenterology":"gastroenterology","surgical gastroenterology":"gastroenterology","anesthesia":"anaesthesia"}
    return m.get(n,n)
def icd3(code):
    m=re.match(r"[A-Z]\d{2}",(code or "").strip().upper())
    return m.group(0) if m else None
EVENT_TYPES=["drug","test","procedure","referral","admission","next_visit"]
