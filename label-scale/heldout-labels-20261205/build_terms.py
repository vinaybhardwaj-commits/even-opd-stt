# Builds plan.json + items_ho.json for the held-out consults lacking complete labels. Terms = signed-Rx drugs (linked_old.json, as v2) + signed-Rx dx / tests / procs (DB13 read-only) + 5 canary decoys (make_decoys, copied from labelrun-v2 plan.py).
import sys,os,json,csv,random,re,html,collections; sys.dont_write_bytecode=True
H=os.path.expanduser("~/oc/fable/heldout-labels-20261205/"); F=os.path.expanduser("~/oc/fable/"); L=F+"labelrun-v2-20261205/"
sys.path.insert(0,H+"pylib"); sys.path.insert(0,"/home/eta/dev/eta-lab/studies/2026-09-24-surgery-30")
from rapidfuzz import fuzz
import mb
SEED=20261204
def strip_html(t): return html.unescape(re.sub(r"<[^>]+>"," ",t or "")).replace("\xa0"," ")
def norm(s): return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9 +]"," ",(s or "").lower())).strip()
def simple_entry(name,typ):
    n=re.sub(r"\s+"," ",strip_html(name)).strip().lstrip("?").strip()
    if len(n)<3 or len(n)>70: return None
    return dict(term=n,type=typ,aliases=[n.lower()])
held={r["consult_uid"]:r for r in csv.DictReader(open(F+"nextevent-v2-20261205/heldout600.tsv"),delimiter="\t")}
need=json.load(open(H+"need.json")); LO=json.load(open(L+"linked_old.json"))["items"]
OLD=json.load(open(L+"plan.json")); oldplan={e["consult_uid"]:e for e in OLD}
dxt=json.load(open(H+"rx_dxtest.json"))   # tests per rx (further_investigation)
rx=sorted({held[u]["rx_uid"] for u in need})
def q(sql):
    c,r,t=mb.query(sql); assert not t; return [dict(zip(c,x)) for x in r]
pc={};pom={}
for i in range(0,len(rx),200):
    IN=",".join("$$%s$$"%x for x in rx[i:i+200])
    for r in q("select uid, general_practitioner_prescription__presenting_complaints::text pc, general_practitioner_prescription__plan_of_management::text pom from \"individuals-prescriptions\" where uid in (%s)"%IN): pc[r["uid"]]=r["pc"]; pom[r["uid"]]=r["pom"]
def extra_terms(u):
    r=held[u]["rx_uid"]; out=[]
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
# decoy pool = unique decoy terms of labelrun-v2 plan (drawn from production-consult term pool)
pool=[];seen=set()
for e in OLD:
    for t in e["terms"]:
        if t["role"]=="decoy" and (t["type"],norm(t["term"])) not in seen:
            seen.add((t["type"],norm(t["term"]))); pool.append(("pool",dict(term=t["term"],type=t["type"],aliases=t["aliases"],sources=["decoy"])))
pool.sort(key=lambda x:(x[1]["type"],x[1]["term"]))
print("decoy pool",len(pool),collections.Counter(t["type"] for _,t in pool))
def make_decoys(cu,own):
    r2=random.Random(f"{SEED}-{cu}")
    own_al=[a for t in own for a in t["aliases"]+[norm(t["term"])]]
    quota=["drug","drug","drug","dx","test"]
    cand=[x for x in pool]; r2.shuffle(cand)
    dec=[];used=set()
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
            if ok(t):
                dec.append(dict(term=t["term"],type=t["type"],aliases=t["aliases"],signed=False,sources=["decoy"],role="decoy")); used.add(norm(t["term"])); break
    assert len(dec)==5,(cu,len(dec))
    return dec
pri={"drug":0,"dx":1,"test":2,"proc":3}
ents=[];skipped=collections.Counter()
for u in sorted(need):
    own=[dict(term=t["term"],type="drug",aliases=t["aliases"],signed=True,sources=t["sources"],role="signed") for t in LO[u]["terms"]]
    nd=len(own)
    for e in extra_terms(u):
        if any(norm(o["term"])==norm(e["term"]) and o["type"]==e["type"] for o in own): continue
        own.append(dict(term=e["term"],type=e["type"],aliases=e["aliases"],signed=True,sources=["signed_rx_"+e["type"]],role="signed"))
    own.sort(key=lambda o:(pri[o["type"]],o["term"])); own=own[:40]
    if not own: skipped["no_own_terms"]+=1; continue
    ents.append(dict(consult_uid=u,own=own))
random.Random(SEED).shuffle(ents)
plan=[];items=[]; PREP=json.load(open(H+"prepped_old.json")) if os.path.exists(H+"prepped_old.json") else {}
nh=0
for e in ents:
    u=e["consult_uid"]; lo=LO[u]
    terms=e["own"]+make_decoys(u,e["own"]); random.Random(f"{SEED}-sh-{u}").shuffle(terms)
    if u in oldplan and oldplan[u]["id"] in PREP:
        p=PREP[oldplan[u]["id"]]; iid=p["id"]; items.append(dict(p,terms=terms))   # reuse prepped audio (gs://.../audio/o####_w#.mp3) read-only
        plan.append(dict(consult_uid=u,id=iid,source="old_eta",minutes=lo["minutes"],terms=terms,audio=dict(kind="reuse"),reused=True))
    else:
        nh+=1; iid="h%04d"%nh
        plan.append(dict(consult_uid=u,id=iid,source="old_eta",minutes=lo["minutes"],terms=terms,audio=dict(kind="cutter",path=lo["path"],r2_prefix=lo["r2_prefix"],ist_date=lo["ist_date"]),reused=False))
json.dump(plan,open(H+"plan.json","w"))
json.dump(dict(set="ho",items=items),open(H+"items_ho_reused.json","w"))
print("plan",len(plan),"reused",sum(p["reused"] for p in plan),"to prep",nh,"skipped",dict(skipped))
print("own types",collections.Counter(t["type"] for p in plan for t in p["terms"] if t["role"]=="signed"))
print("decoy types",collections.Counter(t["type"] for p in plan for t in p["terms"] if t["role"]=="decoy"))
