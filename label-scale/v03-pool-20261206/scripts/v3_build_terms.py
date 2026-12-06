"""v0.2 labeller input for the newly added consults that have NO labelrun-v2 plan (categories B and C). Adapted from heldout-labels-20261205/build_terms.py (read-only Metabase):
terms = signed-Rx drugs (linked_old) + signed-Rx diagnoses / tests / procedures + 5 canary decoys (same make_decoys as labelrun-v2). The labeller never sees a transcript.
Writes labeler/plan_new.json (ids n0001..), labeler/rx_dxtest_new.json."""
import sys,os,json,random,re,html,collections,hashlib; sys.dont_write_bytecode=True
S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S); from common import *
sys.path.insert(0,HO_LAB+"pylib"); sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
from rapidfuzz import fuzz
import mb
SEED=20261204
def strip_html(t): return html.unescape(re.sub(r"<[^>]+>"," ",t or "")).replace("\xa0"," ")
def norm(s): return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9 +]"," ",(s or "").lower())).strip()
def simple_entry(name,typ):
    n=re.sub(r"\s+"," ",strip_html(name)).strip().lstrip("?").strip()
    if len(n)<3 or len(n)>70: return None
    return dict(term=n,type=typ,aliases=[n.lower()])
U=json.load(open(W+"data/universe.json")); LO=json.load(open(LAB0+"linked_old.json"))["items"]
need=sorted(u for u,c in U.items() if c["cat"] in ("B","C") and u in LO and LO[u]["minutes"]>=2 and LO[u].get("rx_uid"))
rxof={u:LO[u]["rx_uid"] for u in need}; rx=sorted(set(rxof.values()))
def q(sql):
    c,r,t=mb.query(sql); assert not t,"truncated"; return [dict(zip(c,x)) for x in r]
pc={};pom={}; dxt=collections.defaultdict(lambda:{"dx":[],"test":[],"comorb":[]})
for i in range(0,len(rx),200):
    IN=",".join("$$%s$$"%x for x in rx[i:i+200])
    for r in q('select uid, general_practitioner_prescription__presenting_complaints::text pc, general_practitioner_prescription__plan_of_management::text pom from "individuals-prescriptions" where uid in (%s)'%IN): pc[r["uid"]]=r["pc"]; pom[r["uid"]]=r["pom"]
    for r in q('select _parent_id p, investigation__name n from "individuals-prescriptions__further_investigation" where _parent_id in (%s)'%IN): dxt[r["p"]]["test"].append(r["n"])
def extra_terms(u):
    r=rxof[u]; out=[]
    try: j=json.loads(pc.get(r) or "[]")
    except Exception: j=[]
    for c in j if isinstance(j,list) else []:
        for d in (c.get("diagnoses") or []) if isinstance(c,dict) else []:
            if d.get("is_differential_diagnosis"): continue
            e=simple_entry(d.get("diagnosis_or_impression",""),"dx")
            if e: out.append(e)
    for n in dxt.get(r,{}).get("test",[]):
        e=simple_entry(n,"test")
        if e: out.append(e)
    try: j=json.loads(pom.get(r) or "[]")
    except Exception: j=[]
    for m in j if isinstance(j,list) else []:
        for sp in (m.get("surgery_or_procedure_recommendation") or []) if isinstance(m,dict) else []:
            e=simple_entry((sp.get("surgery_or_procedure") or {}).get("name",""),"proc")
            if e: out.append(e)
    return out
OLD=json.load(open(LAB0+"plan.json")); pool=[];seen=set()
for e in OLD:
    for t in e["terms"]:
        if t["role"]=="decoy" and (t["type"],norm(t["term"])) not in seen:
            seen.add((t["type"],norm(t["term"]))); pool.append(("pool",dict(term=t["term"],type=t["type"],aliases=t["aliases"],sources=["decoy"])))
pool.sort(key=lambda x:(x[1]["type"],x[1]["term"]))
def make_decoys(cu,own):
    r2=random.Random(f"{SEED}-{cu}"); own_al=[a for t in own for a in t["aliases"]+[norm(t["term"])]]
    quota=["drug","drug","drug","dx","test"]; cand=[x for x in pool]; r2.shuffle(cand); dec=[];used=set()
    def ok(t):
        if norm(t["term"]) in used: return False
        al=[a for a in t["aliases"] if len(a)>=4]
        if not al or len(t["term"])<4: return False
        if any(norm(t["term"])==norm(o["term"]) for o in own): return False
        for a in al:
            for b in own_al:
                if len(b)>=4 and (fuzz.partial_ratio(a,b)>=85 or fuzz.partial_ratio(b,a)>=85): return False
        return True
    for typ in quota+["any"]*5:
        for _,t in cand:
            if len(dec)>=5: break
            if typ!="any" and t["type"]!=typ: continue
            if ok(t): dec.append(dict(term=t["term"],type=t["type"],aliases=t["aliases"],signed=False,sources=["decoy"],role="decoy")); used.add(norm(t["term"])); break
    assert len(dec)==5,(cu,len(dec)); return dec
pri={"drug":0,"dx":1,"test":2,"proc":3}; plan=[]; skipped=collections.Counter(); ents=[]
for u in need:
    own=[dict(term=t["term"],type="drug",aliases=t["aliases"],signed=True,sources=t["sources"],role="signed") for t in LO[u]["terms"]]
    for e in extra_terms(u):
        if any(norm(o["term"])==norm(e["term"]) and o["type"]==e["type"] for o in own): continue
        own.append(dict(term=e["term"],type=e["type"],aliases=e["aliases"],signed=True,sources=["signed_rx_"+e["type"]],role="signed"))
    own.sort(key=lambda o:(pri[o["type"]],o["term"])); own=own[:40]
    if not own: skipped["no_own_terms"]+=1; continue
    ents.append(dict(consult_uid=u,own=own))
random.Random(SEED).shuffle(ents)
for k,e in enumerate(ents):
    u=e["consult_uid"]; lo=LO[u]; terms=e["own"]+make_decoys(u,e["own"]); random.Random(f"{SEED}-sh-{u}").shuffle(terms)
    plan.append(dict(consult_uid=u,id="n%04d"%(k+1),source="old_eta",minutes=lo["minutes"],terms=terms,audio=dict(kind="cutter",path=lo["path"],r2_prefix=lo["r2_prefix"],ist_date=lo["ist_date"]),reused=False,cat=U[u]["cat"]))
os.makedirs(W+"labeler",exist_ok=True); json.dump(plan,open(W+"labeler/plan_new.json","w"))
print("candidates",len(need),"labelable (>=1 signed term)",len(plan),"skipped",dict(skipped),"by cat",dict(collections.Counter(p["cat"] for p in plan)))
print("own types",dict(collections.Counter(t["type"] for p in plan for t in p["terms"] if t["role"]=="signed")),"mean own terms %.1f"%(sum(1 for p in plan for t in p["terms"] if t["role"]=="signed")/max(1,len(plan))))
