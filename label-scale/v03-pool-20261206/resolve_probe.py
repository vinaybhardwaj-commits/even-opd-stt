import sys,os,csv,json,hashlib,collections
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
H=lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]
P=os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/")
cl=list(csv.DictReader(open(P+"targets_clean.tsv"),delimiter="\t")); un=list(csv.DictReader(open(P+"targets_unknown.tsv"),delimiter="\t"))
ix={}
for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
    if l.strip(): j=json.loads(l); ix[j["consult_uid"]]=j
def q(sql):
    c,r,tr=mb.query(sql); assert not tr; return r
def route1(rows):
    # step -> token -> individual
    res={}
    steps={r["consult_uid"]:ix[r["consult_uid"]].get("pqm_step_uid") for r in rows if r["consult_uid"] in ix and ix[r["consult_uid"]].get("pqm_step_uid")}
    inv={s:u for u,s in steps.items()}; sl=list(inv)
    for i in range(0,len(sl),200):
        IN=",".join("\x27%s\x27"%s for s in sl[i:i+200])
        for s,tok,ind,sr in q("select s.uid,s.token_uid,t.metadata->>\x27INDIVIDUAL_UID\x27,s.metadata->>\x27SERVICE_REQUEST_UID\x27 from queue_token_steps s left join queue_tokens t on t.uid=s.token_uid where s.uid in (%s)"%IN):
            res[inv[s]]={"step":s,"token":tok,"ind":H(ind) if ind else None,"sr":sr}
    return res
def route2(rows):
    res={}
    ul=[r["consult_uid"] for r in rows]
    for i in range(0,len(ul),200):
        IN=",".join("\x27%s\x27"%s for s in ul[i:i+200])
        for u,ind in q("select service_metadata__consult_uid,individual_uid from chart_service_request where service_metadata__consult_uid in (%s) and individual_uid is not null"%IN):
            res.setdefault(u,set()).add(H(ind))
    return res
pq=[r for r in cl if r["consult_uid"].startswith("pqm_")]
print("clean pqm",len(pq),"clean plain",len(cl)-len(pq))
r1=route1(pq); ok=sum(1 for r in pq if r["consult_uid"] in r1 and r1[r["consult_uid"]]["ind"] in r["patient_keys"].split(","))
print("route1 on clean pqm: resolved",sum(1 for u,v in r1.items() if v["ind"]),"match",ok,"of",len(pq))
r2=route2(cl); ok2=sum(1 for r in cl if r["consult_uid"] in r2 and r2[r["consult_uid"]]&set(r["patient_keys"].split(",")))
print("route2 on clean:",len(r2),"match",ok2)
u1=route1(un); print("unknown route1 resolved",sum(1 for v in u1.values() if v["ind"]),"of",len(un)); 
c=collections.Counter(); 
for u,v in u1.items(): c["tok" if v["token"] else "notok"]+=1; c["ind" if v["ind"] else "noind"]+=1; c["sr" if v["sr"] else "nosr"]+=1
print(dict(c))
u2=route2(un); print("unknown route2 resolved",len(u2))
json.dump({"r1":u1,"r2":{k:sorted(v) for k,v in u2.items()}},open("data/probe_unknown_routes.json","w"))
