import json,os,sys,glob,shutil,numpy as np,collections
H="/home/eta/oc/fable/nextevent-20261205/"; R="/home/eta/oc/fable/refute-nextevent-20261205/"
sys.path.insert(0,H); import norm_ev as N
sp=collections.defaultdict(list)
for l in open(H+"spend.jsonl"):
    d=json.loads(l)
    if d["engine"]=="saaras": sp[d["consult_uid"]].append(d["tin"])
mine={json.loads(l)["consult_uid"]:json.loads(l)["tin"] for l in open(R+"spend_refute.jsonl")}
print("input-token fidelity (builder vs refuter):",[(u[:6],sp[u][-1],t) for u,t in mine.items()])
TESTS=[t for t in N.TEST_NAMES if t!="other test"]; PROCS=[p for p in N.PROC_NAMES if p!="other surgery"]
def fp(x):
    try: return min(1,max(0,float(x)))
    except: return 0.0
def vec(f):
    d=json.load(open(f))
    if not d.get("ok"): return None
    nx=d["parsed"].get("predicted_next_90d") or {}
    v={}
    for it in nx.get("drugs") or []:
        for k in N.drug_components(str(it.get("name",""))): v["drug:"+k]=max(v.get("drug:"+k,0),fp(it.get("probability")))
    for it in nx.get("procedures_done") or []:
        k=N.proc_class(str(it.get("name","")).lower()); v["proc:"+str(k)]=fp(it.get("probability"))
    for it in nx.get("tests_done") or []:
        k=N.test_canon(str(it.get("name","")).lower()); v["test:"+str(k)]=fp(it.get("probability"))
    v["admission"]=fp((nx.get("admission") or {}).get("probability")); v["next_visit"]=fp((nx.get("next_visit") or {}).get("probability"))
    return v
us=sorted(mine)
sds=collections.defaultdict(list); jac=[]
for u in us:
    vs=[vec(H+"outputs/saaras/%s.json"%u)]+[vec(R+"%s/saaras/%s.json"%(r,u)) for r in ("rerun1","rerun2")]
    vs=[v for v in vs if v]
    keys=set().union(*vs)
    for k in keys:
        a=[v.get(k,0.0) for v in vs]; sds[k.split(":")[0]].append(np.std(a,ddof=1))
    dk=[{k for k in v if k.startswith("drug:") and v[k]>=0.3} for v in vs]
    for i in range(len(dk)):
        for j in range(i+1,len(dk)):
            un=dk[i]|dk[j]; jac.append(len(dk[i]&dk[j])/len(un) if un else 1)
    print(u[:8],"n_runs",len(vs),"adm",[round(v["admission"],2) for v in vs],"nv",[round(v["next_visit"],2) for v in vs])
for k,v in sds.items(): print("per-item SD %-10s n=%d mean=%.3f max=%.3f"%(k,len(v),np.mean(v),np.max(v)))
print("drug set (p>=.3) Jaccard between runs: mean %.2f"%np.mean(jac))
# NES swap: replace 10 consults with rerun outputs
for r in ("rerun1","rerun2"):
    d=R+"swap_%s/saaras/"%r; os.makedirs(d,exist_ok=True)
    for f in glob.glob(H+"outputs/saaras/*.json"):
        dst=d+os.path.basename(f)
        if not os.path.exists(dst): os.symlink(f,dst)
    for u in us:
        src=R+"%s/saaras/%s.json"%(r,u); dst=d+u+".json"
        if json.load(open(src)).get("ok"):
            if os.path.islink(dst): os.remove(dst)
            shutil.copy(src,dst)
