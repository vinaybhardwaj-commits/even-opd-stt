# independent re-score (refuter). Reuses norm_ev only for name normalisation.
import json,os,sys,collections,numpy as np
H="/home/eta/oc/fable/nextevent-20261205/"
sys.path.insert(0,H); import norm_ev as N
ENG=sys.argv[1].split(","); OUTDIR=sys.argv[2] if len(sys.argv)>2 else H+"outputs/"; B=int(sys.argv[3]) if len(sys.argv)>3 else 1000
sel=json.load(open(H+"heldout_full.json")); pat={c["consult_uid"]:c["patient_key"] for c in sel}
out={json.loads(l)["consult_uid"]:json.loads(l) for l in open(H+"outcomes.jsonl")}
U=[c["consult_uid"] for c in sel]
TESTS=[t for t in N.TEST_NAMES if t!="other test"]; PROCS=[p for p in N.PROC_NAMES if p!="other surgery"]
def fp(x):
    try: return min(1.0,max(0.0,float(x)))
    except: return 0.0
def items(lst,kind):
    d={}
    for it in lst or []:
        if not isinstance(it,dict) or not it.get("name"): continue
        nm=str(it["name"]); p=fp(it.get("probability"))
        if kind=="drug": ks=N.drug_components(nm)
        elif kind=="test":
            k=nm.lower().strip(); k=k if k in TESTS else N.test_canon(k); ks=[k] if k and k!="other test" else []
        else:
            k=nm.lower().strip(); k=k if k in PROCS else N.proc_class(k); ks=[k] if k and k!="other surgery" else []
        for k in ks: d[k]=max(d.get(k,0.0),p)
    return d
def load(e,u):
    f=OUTDIR+"%s/%s.json"%(e,u)
    if not os.path.exists(f): return None
    d=json.load(open(f))
    if not d.get("ok"): return None
    nx=d["parsed"].get("predicted_next_90d") or {}
    g=lambda k:(nx.get(k) if isinstance(nx.get(k),dict) else {})
    return dict(drug=items(nx.get("drugs"),"drug"),test=items(nx.get("tests_done"),"test"),procedure=items(nx.get("procedures_done"),"proc"),
                admission=fp(g("admission").get("probability")),next_visit=fp(g("next_visit").get("probability")))
VOC=sorted({k for o in out.values() for k in o["T1"]["drug"]})
def truth(u,typ,variant):
    o=out[u]; T=o["T1"]
    if typ in ("drug","drug11"):
        t=T["drug"]
        if variant=="nod0": return {k for k,v in t.items() if v["days"]>=1}
        if variant=="nod1": return {k for k,v in t.items() if v["days"]>=2}
        if variant=="notT0": return {k for k,v in t.items() if k not in set(o["T0"]["drug"])}
        return set(t)
    if typ in ("test","procedure"): return set(T[typ])-{"other test","other surgery"}
    if typ=="admission":
        a=T["admission"]; 
        if a is None: return False
        return (a["days"]>=1) if variant=="nod0" else True
    if typ=="next_visit": return T["next_visit"] is not None
def pairs(e,variant="base"):
    P={t:[] for t in ("drug","drug11","test","procedure","admission","next_visit")}
    miss=0
    for u in U:
        p=load(e,u)
        if p is None: miss+=1; continue
        T=out[u]["T1"]
        tr=truth(u,"drug",variant)
        for k in tr|set(p["drug"]): P["drug"].append((u,k in tr,p["drug"].get(k,0.0)))
        for k in VOC: P["drug11"].append((u,k in tr,p["drug"].get(k,0.0)))
        P["next_visit"].append((u,truth(u,"next_visit",variant),p["next_visit"]))
        if T["kx_linked"]:
            for typ,uni in (("test",TESTS),("procedure",PROCS)):
                tr2=truth(u,typ,variant)
                for k in uni: P[typ].append((u,k in tr2,p[typ].get(k,0.0)))
            P["admission"].append((u,truth(u,"admission",variant),p["admission"]))
    return P,miss
def wauc(lab,sc,w):
    pos=lab; neg=~lab
    sn=sc[neg]; wn=w[neg]; o=np.argsort(sn); sn=sn[o]; wn=wn[o]; cw=np.concatenate([[0],np.cumsum(wn)])
    sp=sc[pos]; wp=w[pos]
    lo=np.searchsorted(sn,sp,"left"); hi=np.searchsorted(sn,sp,"right")
    num=(wp*(cw[lo]+0.5*(cw[hi]-cw[lo]))).sum(); den=wp.sum()*wn.sum()
    return num/den if den>0 else np.nan
PK=sorted(set(pat.values())); PI={k:i for i,k in enumerate(PK)}
def arrs(L): return np.array([PI[pat[u]] for u,_,_ in L]),np.array([l for _,l,_ in L],bool),np.array([s for _,_,s in L],float)
rng=np.random.default_rng(777)
W=np.array([np.bincount(rng.integers(0,len(PK),len(PK)),minlength=len(PK)) for _ in range(B)],float)
V10=("drug","test","procedure","admission","next_visit"); V11=("drug11","test","procedure","admission","next_visit")
for variant in sys.argv[4].split(",") if len(sys.argv)>4 else ["base"]:
    res={}; boots={}
    for e in ENG:
        P,miss=pairs(e,variant); A={t:arrs(P[t]) for t in P}
        point={t:wauc(A[t][1],A[t][2],np.ones(len(A[t][1]))) for t in P}
        npos={t:int(A[t][1].sum()) for t in P}
        bt={t:np.array([wauc(A[t][1],A[t][2],W[b][A[t][0]]) for b in range(B)]) for t in P}
        res[e]=(point,npos,miss); boots[e]=bt
    print("=== variant",variant)
    for e in ENG:
        point,npos,miss=res[e]
        n10=np.mean([point[t] for t in V10]); n11=np.mean([point[t] for t in V11])
        b10=np.nanmean(np.stack([boots[e][t] for t in V10]),0); b11=np.nanmean(np.stack([boots[e][t] for t in V11]),0)
        print("%-8s miss=%d NES10=%.3f [%.3f,%.3f] NES11=%.3f [%.3f,%.3f] | "%(e,miss,n10,*np.percentile(b10,[2.5,97.5]),n11,*np.percentile(b11,[2.5,97.5]))+" ".join("%s=%.3f(%d)"%(t,point[t],npos[t]) for t in P))
    for i,e in enumerate(ENG):
        for f in ENG[i+1:]:
            for nm,V in (("v10",V10),("v11",V11)):
                d=np.nanmean(np.stack([boots[e][t] for t in V]),0)-np.nanmean(np.stack([boots[f][t] for t in V]),0)
                pt=np.mean([res[e][0][t] for t in V])-np.mean([res[f][0][t] for t in V])
                print("  %s %s-%s = %+.3f CI [%+.3f,%+.3f] sd=%.3f"%(nm,e,f,pt,*np.percentile(d,[2.5,97.5]),d.std()))
            for t in V11:
                d=boots[e][t]-boots[f][t]; print("    comp %s %s-%s %+.3f CI [%+.3f,%+.3f]"%(t,e,f,res[e][0][t]-res[f][0][t],*np.percentile(d,[2.5,97.5])))
