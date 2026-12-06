"""Per-consult hint lists for the 600 held-out consults (decode with hints). Sources: the consult's PRE-consult history (eval history.jsonl: prior diagnoses,
medications, current meds, tests, procedures) + the Even clinical lexicon (~/eta-router/lexicon_v1.json copy, md5 60be3c43...: global top terms + that doctor's terms).
NEVER the same consult's prescription. Output data/hints.json {uid: [english words]} and transliterations via IndicXlit cache (data/hint_xlit.jsonl)."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import subprocess,collections
LOG=W+"logs/prep_hints.log"
STOP=set("with without and the for of in on to a an or plus tab tablet tablets cap capsule syrup inj injection cream gel oral nasal drops drop ointment mg ml ear eye test other general advice acute chronic unspecified left right both pain".split())
def words(s):
    return [w for w in re.findall(r"[a-z]{4,}",(s or "").lower()) if w not in STOP]
def terms_from_hist(h):
    t=[]
    for d in h.get("prior_diagnoses",[]): t+=d.get("dx",[])
    for d in h.get("prior_medications",[]): t+=d.get("drugs",[])
    t+=h.get("current_medications_120d",[])
    for d in h.get("prior_tests",[]): t+=d.get("tests",[])
    for d in h.get("prior_procedures_surgeries",[]): t+=[d.get("procedure",""),d.get("name","")]
    return t
lex=json.load(open(W+"data/lexicon_v1.json"))
def lex_terms(doc):
    out=[]
    for part in ("generic","brand","inv","dx"):
        out+=[t for t,c in (lex["global"].get(part,[])[:400] if part!="dx" else lex["global"][part][:150])]
    d=lex["doctors"].get(doc,{})
    for part in ("generic","brand","inv"): out+=[t for t,c in d.get(part,[])[:150]]
    return out
held=json.load(open(NV2+"heldout_full.json"))
hist={json.loads(l)["consult_uid"]:json.loads(l) for l in open(NV2+"history.jsonl")}
H={};allw=set()
for c in held:
    u=c["consult_uid"]; ws=[]
    for t in terms_from_hist(hist.get(u,{})): ws+=words(t)
    hw=set(ws); lw=set(w for t in lex_terms(c.get("doctor_id")) for w in words(t))
    H[u]={"history":sorted(hw),"lexicon":sorted(lw-hw)}; allw|=hw|lw
json.dump(H,open(W+"data/hints.json","w")); log("consults %d, unique english hint words %d, mean history words %.1f"%(len(H),len(allw),sum(len(v["history"]) for v in H.values())/len(H)),LOG)
cache_p=W+"data/xlit_cache.jsonl"; cache=set()
if os.path.exists(cache_p):
    for l in open(cache_p): r=json.loads(l); cache.add((r["w"],r["lang"]))
tin=W+"data/xlit_in_hints.jsonl"; n=0
with open(tin,"w") as f:
    for w in sorted(allw):
        for l in LANGS:
            if (w,l) not in cache: f.write(json.dumps({"w":w,"lang":l})+"\n"); n+=1
log("hint transliterations still needed: %d (written to %s; run xlit_batch.py on it, venv_xlit)"%(n,tin),LOG)
