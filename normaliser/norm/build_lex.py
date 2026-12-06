"""Build canonical clinical lexicon from TRAIN-SIDE sources only: lexicon_v1.json (160k signed Rx; 100 consults excluded) + hand abbreviation table
+ optional Pulse formulary TSVs (R3-*.tsv) if present. Never reads heldout labels. Writes work/lex_base.json"""
import json,re,os,sys,glob
sys.dont_write_bytecode=True
F=os.path.expanduser("~/oc/fable/"); HERE=os.path.dirname(os.path.abspath(__file__))+"/../"
L=json.load(open(F+"sttft-v2-20261205/data/lexicon_v1.json"))
protect=set(L["protect"])|set(L["avoid"])
ent={}
def add(canon,kind,forms=()):
    canon=re.sub(r"\s+"," ",canon).strip()
    if len(canon)<3: return
    e=ent.setdefault(canon.lower(),{"canon":canon,"kind":kind,"forms":[]})
    for f in forms:
        if f and f not in e["forms"]: e["forms"].append(f)
def title(s): return " ".join(w if (w.isupper() and len(w)<=5) else w.capitalize() for w in s.split())
for g,n in L["global"]["generic"]:
    if g in protect or len(g)<6: continue
    add(g.capitalize(),"generic")
for b,n in L["global"]["brand"]:
    if b in protect or len(b)<5: continue
    core=re.split(r"[-\s]",b)[0]
    add(title(b.replace("-"," ")),"brand")
for t,n in L["global"]["inv"]:
    t=re.sub(r"^even[\s-]+","",t); t=re.sub(r"\(.*?\)"," ",t); t=re.sub(r"[-,]\s*(whole blood|serum|stool.*|urine.*)$","",t).strip()
    if len(t)<5 or t in protect: continue
    add(title(t),"test")
for t,n in L["global"]["dx"]:
    t=re.sub(r"\(.*?\)"," ",t).split("/")[0].strip()
    if len(t)<6 or t in protect: continue
    add(title(t),"dx")
# abbreviations (canonical, kind). Letter-name spellings are generated in normalise.py
ABBR="CBC LFT KFT RFT HbA1c USG MRI CT ECG EEG EMG NCS ECHO TSH FSH LH PPBS FBS RBS ESR CRP HIV HBsAg PCOS BPH GERD COPD IBS UTI PID CKD AKI IHD DM HTN TB PSA PFT TMT CXR KUB LDL HDL VDRL INR PT APTT PAP B12 T3 T4 OGTT HCG DEXA".split()
for a in ABBR: add(a,"abbr")
# spoken expansions -> canonical abbreviation (only unambiguous ones)
EXP={"HbA1c":["glycosylated haemoglobin","glycated hemoglobin","glycosylated hemoglobin","a one c","hemoglobin a1c"],"CBC":["complete blood count","complete blood picture"],"LFT":["liver function test","liver function tests"],
"KFT":["kidney function test","renal function test"],"USG":["ultrasonography","ultrasound scan"],"ECG":["electrocardiogram","e c g"],"PCOS":["polycystic ovarian syndrome","polycystic ovary syndrome"],
"BPH":["benign prostatic hyperplasia"],"GERD":["gastroesophageal reflux disease"],"TSH":["thyroid stimulating hormone"],"ESR":["erythrocyte sedimentation rate"],"CRP":["c reactive protein"],"PPBS":["post prandial blood sugar","postprandial blood sugar"],"FBS":["fasting blood sugar"]}
for k,v in EXP.items(): add(k,"abbr",[x for x in v if len(x.split())<=5 and re.fullmatch(r'(?:[a-z]\s|\d\s|one\s)*[a-z0-9]+',x)])  # letter spellings only; expansions are valid forms already and are not rewritten
# Pulse formulary (DB13) if delivered
for p in sorted(glob.glob(F+"clinical-lexicon-20261206/out/sql-results/R3-*.tsv")):
    kind="brand" if "medic" in p else "test" if "invest" in p else "proc"
    for i,l in enumerate(open(p,encoding="utf8")):
        c=l.rstrip("\n").split("\t")
        if i==0 and c[0].lower() in("brand_name","name"): continue
        for x in c[:2]:
            x=re.sub(r"\(.*?\)|\d+(\.\d+)?\s*(mg|ml|mcg|gm|g|iu)\b.*","",x).strip()
            if len(x)>=5 and x.lower() not in protect: add(title(x),kind if x is c[0] else "generic")
json.dump({"entries":list(ent.values()),"n":len(ent)},open(HERE+"work/lex_base.json","w"),ensure_ascii=False)
from collections import Counter
print(len(ent),Counter(e["kind"] for e in ent.values()))
