"""usage: python3 -B score_v2.py [--engines floor,ceiling,saaras,saaras_rx,mini] [--boot 1000]
Re-runnable: picks up every mini output present (outputs/mini/run*/). Definitions: REPORT.md part A."""
import os,sys,json,glob,collections,argparse
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v3-20261205/evalrun"))
import norm_ev as N
V=os.path.expanduser("~/oc/fable/sttft-v3-20261205/evalrun/")
ap=argparse.ArgumentParser(); ap.add_argument("--engines",default="ceiling,saaras_fill,mini,mini_ctc_base,ft_v2_nohint,v02_ctc,v02_rnnt"); ap.add_argument("--boot",type=int,default=1000)
a=ap.parse_args()
TH=0.30
sel=json.load(open(V+"heldout_full.json")); U=[c["consult_uid"] for c in sel]; ci={u:i for i,u in enumerate(U)}
meta={c["consult_uid"]:c for c in sel}; pat=[c["patient_key"] for c in sel]
out={}
for l in open(V+"outcomes.jsonl"):
    d=json.loads(l); out[d["consult_uid"]]=d
hist={json.loads(l)["consult_uid"]:json.loads(l) for l in open(V+"history.jsonl")}
hdrug={u:{x for m in h["prior_medications"] for x in m["drugs"]}|set(h["current_medications_120d"]) for u,h in hist.items()}
TESTS=[t for t in N.TEST_NAMES if t!="other test"]; PROCS=[p for p in N.PROC_NAMES if p!="other surgery"]
VOC=sorted({k for o in out.values() for k in o["T1"]["drug"]})
def fnum(x):
    try: return max(0.0,min(1.0,float(x)))
    except Exception: return 0.0
def items(lst,kind):
    d={}
    for it in lst or []:
        if not isinstance(it,dict) or not it.get("name"): continue
        nm=it["name"]; p=fnum(it.get("probability"))
        if kind=="drug": ks=N.drug_components(str(nm))
        elif kind=="test":
            k=str(nm).lower().strip(); k=k if k in TESTS else N.test_canon(k); ks=[k] if k and k!="other test" else []
        elif kind=="proc":
            k=str(nm).lower().strip(); k=k if k in PROCS else N.proc_class(k); ks=[k] if k and k!="other surgery" else []
        else: ks=[N.spec_norm(str(nm))]
        for k in ks: d[k]=max(d.get(k,0),p)
    return d
def one_run(P):
    pl=P.get("predicted_plan") or {}; nx=P.get("predicted_next_90d") or {}
    g=lambda x,k:(x.get(k) if isinstance(x.get(k),dict) else {})
    nv=g(nx,"next_visit")
    return dict(t0=dict(drug=items(pl.get("drugs"),"drug"),test=items(pl.get("tests"),"test"),procedure=items(pl.get("procedures"),"proc"),referral=items(pl.get("referrals"),"ref"),admission={"adm":fnum(g(pl,"admission_advised").get("probability"))}),
        t1=dict(drug=items(nx.get("drugs"),"drug"),adm=fnum(g(nx,"admission").get("probability")),proc=items(nx.get("procedures_done"),"proc"),nv=fnum(nv.get("probability"))))
def load(engine):
    """-> dict uid -> aggregated prediction, parse stats"""
    agg={}; att=0; fail=0; nruns=0
    for u in U:
        runs=[]
        for f in sorted(glob.glob(V+"outputs/%s/run*/%s.json"%(engine,u))):
            try: d=json.load(open(f))
            except Exception: continue
            att+=1
            if d.get("ok"): runs.append(one_run(d["parsed"]))
            else: fail+=1
        if not runs and att==0: pass
        if runs or glob.glob(V+"outputs/%s/run*/%s.json"%(engine,u)): agg[u]=(runs,)
    P={}
    for u,(runs,) in agg.items():
        n=len(runs)
        def avg(path):
            keys=set(); 
            for r in runs: keys|=set(path(r))
            return {k:sum(path(r).get(k,0) for r in runs)/n for k in keys} if n else {}
        def vote(path):
            if not n: return set()
            return {k for k in {k for r in runs for k in path(r)} if sum(1 for r in runs if path(r).get(k,0)>=TH)*2>n}
        t0={c:vote(lambda r,c=c:r["t0"][c]) for c in ("drug","test","procedure","referral")}
        t0["admission"]={"adm"} if (n and sum(1 for r in runs if r["t0"]["admission"]["adm"]>=TH)*2>n) else set()
        t1=dict(drug=avg(lambda r:r["t1"]["drug"]),adm=(sum(r["t1"]["adm"] for r in runs)/n if n else 0.0),proc=avg(lambda r:r["t1"]["proc"]),nv=(sum(r["t1"]["nv"] for r in runs)/n if n else 0.0))
        t1["esc"]=max([t1["adm"]]+list(t1["proc"].values())) if n else 0.0
        P[u]=dict(t0=t0,t1=t1,n=n)
    return P,dict(attempted_runs=att,failed_runs=fail,consults=len(agg),consults_no_parse=sum(1 for p in P.values() if p["n"]==0))
CATS=("drug","test","procedure","referral","admission")
def truth0(u,c):
    t=out[u]["T0"]
    if c=="admission": return {"adm"} if t["admission"] else set()
    return set(t[c])-{"other test","other surgery"}
# per-consult arrays
def arrays(P,uids):
    A={c:np.zeros((len(uids),3)) for c in CATS}   # tp fp fn
    for j,u in enumerate(uids):
        p=P[u] if u in P else None
        for c in CATS:
            tr=truth0(u,c); pr=p["t0"][c] if p else set()
            A[c][j]=(len(tr&pr),len(pr-tr),len(tr-pr))
    return A
def f1w(x,w):
    tp,fp,fn=(x[:,0]*w).sum(),(x[:,1]*w).sum(),(x[:,2]*w).sum()
    if tp+fn<=0: return np.nan   # refuter fix: a category with no true items in the (re)sample is undefined for EVERY engine (truth is engine-independent), never 0 for one engine and nan for another
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn>0 else np.nan
def macrow(x,w):
    d=2*x[:,0]+x[:,1]+x[:,2]; ok=(d>0)&(w>0)&((x[:,0]+x[:,2])>0)   # same rule: consults with no true item in the category are dropped for every engine
    if not ok.any(): return np.nan
    f=np.where(d>0,2*x[:,0]/np.where(d>0,d,1),0); return (f[ok]*w[ok]).sum()/w[ok].sum()
def auc_w(lab,sc,w):
    keep=w>0
    if not keep.any(): return np.nan
    l=lab[keep]; s=sc[keep]; ww=w[keep].astype(float)
    uq,inv=np.unique(s,return_inverse=True)
    wp=np.bincount(inv,weights=ww*l,minlength=len(uq)); wn=np.bincount(inv,weights=ww*(~l),minlength=len(uq))
    cn=np.cumsum(wn)-wn; den=wp.sum()*wn.sum()
    return (wp*(cn+0.5*wn)).sum()/den if den>0 else np.nan
def nes_data(P,uids):
    D={}
    li=[];ll=[];ss=[]
    for j,u in enumerate(uids):
        ex=hdrug[u]|set(out[u]["T0"]["drug"]); tr=set(out[u]["T1"]["drug"]); pd=P[u]["t1"]["drug"] if u in P else {}
        for k in VOC:
            if k in ex: continue
            li.append(j); ll.append(k in tr); ss.append(pd.get(k,0.0))
    D["drug"]=(np.array(li),np.array(ll,bool),np.array(ss))
    n=len(uids)
    D["esc"]=(np.arange(n),np.array([out[u]["T1"]["escalation"]["yes"] for u in uids]),np.array([P[u]["t1"]["esc"] if u in P else 0.0 for u in uids]))
    D["nv"]=(np.arange(n),np.array([out[u]["T1"]["next_visit"] is not None for u in uids]),np.array([P[u]["t1"]["nv"] if u in P else 0.0 for u in uids]))
    return D
def nes_w(D,w):
    r={}
    for k,(pi,lab,sc) in D.items(): r[k]=auc_w(lab,sc,w[pi])
    r["nes"]=np.nanmean([r["drug"],r["esc"],r["nv"]]); return r
def run_subset(engines,Pd,uids,B,tag):
    uids=list(uids); n=len(uids); pk=sorted({pat[ci[u]] for u in uids}); pidx={k:i for i,k in enumerate(pk)}
    cp=np.array([pidx[pat[ci[u]]] for u in uids])
    A={e:arrays(Pd[e],uids) for e in engines}; D={e:nes_data(Pd[e],uids) for e in engines}
    rng=np.random.default_rng(20261205)
    pt={}
    w1=np.ones(n)
    for e in engines:
        r={}
        for c in CATS: r["micro_"+c]=f1w(A[e][c],w1); r["macro_"+c]=macrow(A[e][c],w1)
        r["T0"]=np.nanmean([r["micro_"+c] for c in ("drug","test","procedure","referral")])
        r.update({"auc_"+k:v for k,v in nes_w(D[e],w1).items()}); pt[e]=r
    boots={e:collections.defaultdict(list) for e in engines}
    for b in range(B):
        pw=np.bincount(rng.integers(0,len(pk),len(pk)),minlength=len(pk)); w=pw[cp].astype(float)
        for e in engines:
            for c in ("drug","test","procedure","referral"): boots[e]["micro_"+c].append(f1w(A[e][c],w))
            boots[e]["T0"].append(np.nanmean([boots[e]["micro_"+c][-1] for c in ("drug","test","procedure","referral")]))
            nr=nes_w(D[e],w); boots[e]["nes"].append(nr["nes"])
            for k in ("drug","esc","nv"): boots[e]["auc_"+k].append(nr[k])
    return pt,{e:{k:np.array(v) for k,v in boots[e].items()} for e in engines}
engs=[e for e in a.engines.split(",") if glob.glob(V+"outputs/%s/run*/*.json"%e)]
Pd={};stats={}
for e in engs: Pd[e],stats[e]=load(e)
f3=lambda x:"nan" if x!=x else "%.3f"%x
ci95=lambda v:"%s to %s"%(f3(np.nanpercentile(v,2.5)),f3(np.nanpercentile(v,97.5)))
L=[]; J={}
# mini subset
mini_set=[u for u in U if "mini" in Pd and u in Pd["mini"] and Pd["mini"][u]["n"]>0]
def section(title,uids,engines):
    pt,bt=run_subset(engines,Pd,uids,a.boot,title)
    L.append("\n### %s (n=%d consults, %d patients)\n"%(title,len(uids),len({pat[ci[u]] for u in uids})))
    L.append("T0 plan recovery, micro-F1 (macro-F1 in brackets), threshold 0.30, majority vote of runs\n")
    L.append("| engine | drug | test | procedure | referral | admission | HEADLINE T0 (mean micro of 4) | 95% CI |"); L.append("|---|---|---|---|---|---|---|---|")
    for e in engines:
        r=pt[e]; L.append("| %s | %s (%s) | %s (%s) | %s (%s) | %s (%s) | %s (%s) | %s | %s |"%(e,*[x for c in CATS for x in (f3(r["micro_"+c]),f3(r["macro_"+c]))],f3(r["T0"]),ci95(bt[e]["T0"])))
    L.append("\nCleaned NES (mean of AUROC: new drug, escalation, next visit)\n")
    L.append("| engine | NES | 95% CI | new-drug AUROC | escalation AUROC | next-visit AUROC |"); L.append("|---|---|---|---|---|---|")
    for e in engines:
        r=pt[e]; L.append("| %s | %s | %s | %s | %s | %s |"%(e,f3(r["auc_nes"]),ci95(bt[e]["nes"]),f3(r["auc_drug"]),f3(r["auc_esc"]),f3(r["auc_nv"])))
    L.append("\nPaired bootstrap differences (A minus B); detectable difference = 2.8 x SD of the paired difference\n")
    L.append("| A - B | T0 headline diff (95% CI) | T0 detectable | NES diff (95% CI) | NES detectable |"); L.append("|---|---|---|---|---|")
    for i,e in enumerate(engines):
        for f in engines[i+1:]:
            d0=bt[e]["T0"]-bt[f]["T0"]; d1=bt[e]["nes"]-bt[f]["nes"]
            L.append("| %s - %s | %s (%s) | %s | %s (%s) | %s |"%(e,f,f3(np.nanmean(d0)),ci95(d0),f3(2.8*np.nanstd(d0)),f3(np.nanmean(d1)),ci95(d1),f3(2.8*np.nanstd(d1))))
    J[title]=dict(point={e:{k:(None if v!=v else float(v)) for k,v in pt[e].items()} for e in engines})
    return pt
base=[e for e in ("floor","ceiling","saaras","saaras_fill","saaras_rx") if e in Pd]
L.append("# RESULTS v2 (generated by score_v2.py)\n")
L.append("Parse statistics (runs attempted = parsed or failed after 4 attempts):\n")
L.append("| engine | consults with outputs | runs | failed runs | failure rate | consults with no parsed run |"); L.append("|---|---|---|---|---|---|")
for e in engs: s=stats[e]; L.append("| %s | %d | %d | %d | %.2f%% | %d |"%(e,s["consults"],s["attempted_runs"],s["failed_runs"],100*s["failed_runs"]/max(1,s["attempted_runs"]),s["consults_no_parse"]))
# attempts log summary
try:
    ac=collections.Counter()
    for l in open(V+"attempts.jsonl"):
        d=json.loads(l); ac[d["engine"]+" "+d["outcome"].split(" ")[0]]+=1
    L.append("\nAttempt log (all calls incl. retries): "+"; ".join("%s=%d"%kv for kv in sorted(ac.items())))
except FileNotFoundError: pass
pass
hasS=[u for u in U if meta[u]["saaras"]]
pass
for m in ("codemix","transcribe"):
    uu=[u for u in hasS if meta[u]["saaras_mode"]==m]
    pass
pass
em=[e for e in ("ceiling","saaras_fill","mini","mini_ctc_base","ft_v2_nohint","v02_ctc","v02_rnnt") if e in Pd]
ft_set=[u for u in mini_set if all(u in Pd[e] and Pd[e][u]["n"]>0 for e in em)]   # refuter fix: ONE consult set filtered on EVERY compared engine (ceiling and Mini included)
if "v02_ctc" in Pd and "v02_rnnt" in Pd and ft_set:
    section("v0.2 vs v0.1 vs baselines: consults with Mini AND all fine-tuned transcripts",ft_set,em)
    fs=[u for u in ft_set if meta[u]["saaras"]]
    section("v0.2 vs v0.1 vs baselines: subset with an original Saaras v4 track",fs,em)
open(os.path.expanduser("~/oc/fable/sttft-v3-20261205/out/results_v02.md"),"w").write("\n".join(L)+"\n"); json.dump(J,open(os.path.expanduser("~/oc/fable/sttft-v3-20261205/out/scores_v02.json"),"w"),indent=1)
print("\n".join(L))
