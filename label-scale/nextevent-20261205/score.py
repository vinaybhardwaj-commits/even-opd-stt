"""usage: python3 -B score.py ENGINE[,ENGINE...] [--out results.md]   (definitions: REPORT.md part A, frozen)"""
import os,sys,json,collections,argparse,random
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import norm_ev as N
H=os.path.expanduser("~/oc/fable/nextevent-20261205/")
ap=argparse.ArgumentParser(); ap.add_argument("engines"); ap.add_argument("--out",default=""); ap.add_argument("--boot",type=int,default=1000)
a=ap.parse_args(); ENG=a.engines.split(",")
TH=0.30
sel=json.load(open(H+"heldout_full.json")); order=[c["consult_uid"] for c in sel]; pat={c["consult_uid"]:c["patient_key"] for c in sel}
out={json.loads(l)["consult_uid"]:json.loads(l) for l in open(H+"outcomes.jsonl")}
TESTS=[t for t in N.TEST_NAMES if t!="other test"]; PROCS=[p for p in N.PROC_NAMES if p!="other surgery"]
def fnum(x):
    try: return max(0.0,min(1.0,float(x)))
    except Exception: return 0.0
def norm_items(lst,kind):
    d={}
    for it in lst or []:
        if not isinstance(it,dict): continue
        nm=it.get("name"); p=fnum(it.get("probability"))
        if not nm: continue
        if kind=="drug": keys=N.drug_components(str(nm))
        elif kind=="test":
            k=str(nm).lower().strip(); k=k if k in TESTS else N.test_canon(k); keys=[k] if k and k!="other test" else []
        elif kind=="proc":
            k=str(nm).lower().strip(); k=k if k in PROCS else N.proc_class(k); keys=[k] if k and k!="other surgery" else []
        else: keys=[N.spec_norm(str(nm))]
        for k in keys: d[k]=max(d.get(k,0),p)
    return d
def pred(engine,u):
    f=H+"outputs/%s/%s.json"%(engine,u)
    if not os.path.exists(f): return None
    d=json.load(open(f))
    if not d.get("ok"): return None
    P=d["parsed"]; pl=P.get("predicted_plan") or {}; nx=P.get("predicted_next_90d") or {}
    g=lambda x,k:(x.get(k) or {}) if isinstance(x.get(k),dict) else {}
    nv=g(nx,"next_visit")
    return dict(
      t0=dict(drug=norm_items(pl.get("drugs"),"drug"),test=norm_items(pl.get("tests"),"test"),procedure=norm_items(pl.get("procedures"),"proc"),referral=norm_items(pl.get("referrals"),"ref"),admission=fnum(g(pl,"admission_advised").get("probability"))),
      t1=dict(drug=norm_items(nx.get("drugs"),"drug"),test=norm_items(nx.get("tests_done"),"test"),procedure=norm_items(nx.get("procedures_done"),"proc"),admission=fnum(g(nx,"admission").get("probability")),next_visit=fnum(nv.get("probability")),
              nv_icd=sorted({N.icd3(x) for x in (nv.get("diagnoses_icd3") or []) if N.icd3(x)})))
def auc(lab,sc):
    lab=np.asarray(lab,bool); sc=np.asarray(sc,float); n1=lab.sum(); n0=len(lab)-n1
    if n1<1 or n0<1: return float("nan")
    r=rankdata(sc); return (r[lab].sum()-n1*(n1+1)/2)/(n1*n0)
DRUGVOC=sorted({k for o in out.values() for k in o["T1"]["drug"]})
def evaluate(engine):
    R={}; 
    for u in order:
        p=pred(engine,u)
        if p is not None: R[u]=p
    n_ok=len(R)
    res=dict(engine=engine,n_scored=n_ok,n_total=len(order))
    # ---- T0 precision/recall
    t0={}
    for typ in ("drug","test","procedure","referral"):
        tp=fp=fn=0
        for u,p in R.items():
            truth=set(out[u]["T0"][typ])-{"other test","other surgery"}
            pr={k for k,v in p["t0"][typ].items() if v>=TH}
            tp+=len(pr&truth); fp+=len(pr-truth); fn+=len(truth-pr)
        P_=tp/(tp+fp) if tp+fp else float("nan"); R_=tp/(tp+fn) if tp+fn else float("nan")
        t0[typ]=dict(precision=P_,recall=R_,f1=(2*P_*R_/(P_+R_) if P_==P_ and R_==R_ and P_+R_>0 else float("nan")),tp=tp,fp=fp,fn=fn,n_true=tp+fn)
    tp=fp=fn=0
    for u,p in R.items():
        tr=bool(out[u]["T0"]["admission"]); pr=p["t0"]["admission"]>=TH
        tp+=tr and pr; fp+=(not tr) and pr; fn+=tr and (not pr)
    t0["admission"]=dict(precision=tp/(tp+fp) if tp+fp else float("nan"),recall=tp/(tp+fn) if tp+fn else float("nan"),tp=tp,fp=fp,fn=fn,n_true=tp+fn)
    res["T0"]=t0
    # ---- T1 pairs
    pairs={}   # type -> list of (consult_uid, label, score)
    def add(typ,u,lab,sc): pairs.setdefault(typ,[]).append((u,bool(lab),sc))
    t1p={}
    for typ in ("drug","test","procedure","admission","next_visit","drug_v11"): pairs[typ]=[]
    pr_rec={t:[0,0,0] for t in ("drug","test","procedure","admission","next_visit")}  # tp fp fn
    for u,p in R.items():
        o=out[u]["T1"]; kx=o["kx_linked"]
        # drug (all)
        truth=set(o["drug"]); pd=p["t1"]["drug"]
        for k in truth|set(pd): add("drug",u,k in truth,pd.get(k,0.0))
        for k in DRUGVOC: add("drug_v11",u,k in truth,pd.get(k,0.0))
        prd={k for k,v in pd.items() if v>=TH}; pr_rec["drug"][0]+=len(prd&truth); pr_rec["drug"][1]+=len(prd-truth); pr_rec["drug"][2]+=len(truth-prd)
        # next_visit (all)
        lab=o["next_visit"] is not None; add("next_visit",u,lab,p["t1"]["next_visit"])
        pv=p["t1"]["next_visit"]>=TH; pr_rec["next_visit"][0]+=lab and pv; pr_rec["next_visit"][1]+=(not lab) and pv; pr_rec["next_visit"][2]+=lab and not pv
        if kx:
            for typ,uni in (("test",TESTS),("procedure",PROCS)):
                truth=set(o[typ])-{"other test","other surgery"}; pt=p["t1"][typ]
                for k in uni: add(typ,u,k in truth,pt.get(k,0.0))
                prd={k for k,v in pt.items() if v>=TH}; pr_rec[typ][0]+=len(prd&truth); pr_rec[typ][1]+=len(prd-truth); pr_rec[typ][2]+=len(truth-prd)
            lab=o["admission"] is not None; add("admission",u,lab,p["t1"]["admission"])
            pv=p["t1"]["admission"]>=TH; pr_rec["admission"][0]+=lab and pv; pr_rec["admission"][1]+=(not lab) and pv; pr_rec["admission"][2]+=lab and not pv
    t1={}
    for typ in pairs:
        if typ=="drug_v11": 
            L=[x[1] for x in pairs[typ]]; S=[x[2] for x in pairs[typ]]
            t1[typ]=dict(auroc=auc(L,S) if sum(L)>=5 else float("nan"),n_pos=int(sum(L)),n_pairs=len(L)); continue
        L=[x[1] for x in pairs[typ]]; S=[x[2] for x in pairs[typ]]; tp,fp,fn=pr_rec[typ]
        t1[typ]=dict(auroc=auc(L,S) if sum(L)>=5 else float("nan"),n_pos=int(sum(L)),n_pairs=len(L),precision=tp/(tp+fp) if tp+fp else float("nan"),recall=tp/(tp+fn) if tp+fn else float("nan"),tp=int(tp),fp=int(fp),fn=int(fn))
    V10=("drug","test","procedure","admission","next_visit"); V11=("drug_v11","test","procedure","admission","next_visit")
    vals=[t1[k]["auroc"] for k in V10 if t1[k]["auroc"]==t1[k]["auroc"]]
    res["T1"]=t1; res["NES"]=float(np.mean(vals)) if vals else float("nan"); res["NES_types"]=[k for k in V10 if t1[k]["auroc"]==t1[k]["auroc"]]
    v11=[t1[k]["auroc"] for k in V11 if t1[k]["auroc"]==t1[k]["auroc"]]; res["NES_v11"]=float(np.mean(v11)) if v11 else float("nan")
    # next visit dx recall (descriptive)
    hit=tot=0
    for u,p in R.items():
        nv=out[u]["T1"]["next_visit"]
        if nv and nv.get("icd3"):
            tot+=len(set(nv["icd3"])); hit+=len(set(nv["icd3"])&set(p["t1"]["nv_icd"]))
    res["next_dx_icd3_recall"]=dict(hit=hit,total=tot)
    return res,pairs
def boot_nes(pairs_by_eng,types_ref,B):
    pk=sorted(set(pat.values())); rng=np.random.default_rng(20261205)
    # per engine, per type arrays with patient index
    pidx={k:i for i,k in enumerate(pk)}
    arr={}
    for e,pairs in pairs_by_eng.items():
        for typ,L in pairs.items():
            arr[(e,typ)]=(np.array([pidx[pat[u]] for u,_,_ in L]),np.array([l for _,l,_ in L],bool),np.array([s for _,_,s in L],float))
    res={e:[] for e in pairs_by_eng}
    for b in range(B):
        w=np.bincount(rng.integers(0,len(pk),len(pk)),minlength=len(pk))
        for e in pairs_by_eng:
            vals=[]
            for typ in types_ref[e]:
                pi,lab,sc=arr[(e,typ)]; ww=w[pi]
                keep=ww>0
                if keep.sum()==0: continue
                l=lab[keep]; s=sc[keep]; wk=ww[keep].astype(float)
                # weighted AUROC via rank with weights
                o=np.argsort(s,kind="mergesort"); s=s[o]; l=l[o]; wk=wk[o]
                # tie-aware weighted rank
                uniq,inv=np.unique(s,return_inverse=True)
                wp=np.bincount(inv,weights=wk*l); wn=np.bincount(inv,weights=wk*(~l))
                cn=np.cumsum(wn)-wn
                num=(wp*(cn+0.5*wn)).sum(); den=wp.sum()*wn.sum()
                if den>0: vals.append(num/den)
            res[e].append(np.mean(vals) if vals else np.nan)
    return {e:np.array(v) for e,v in res.items()}
results={}; allpairs={}
for e in ENG:
    r,pr=evaluate(e); results[e]=r; allpairs[e]=pr
# common NES types (use the types valid for ALL engines so deltas are paired and comparable)
common=[t for t in ("drug","test","procedure","admission","next_visit") if all(results[e]["T1"][t]["auroc"]==results[e]["T1"][t]["auroc"] for e in ENG)]
B=boot_nes(allpairs,{e:common for e in ENG},a.boot)
common11=[("drug_v11" if t=="drug" else t) for t in common]
B11=boot_nes(allpairs,{e:common11 for e in ENG},a.boot)
for e in ENG:
    v=B[e][~np.isnan(B[e])]
    results[e]["NES_common_types"]=common; results[e]["NES_common"]=float(np.mean([results[e]["T1"][t]["auroc"] for t in common])) if common else float("nan")
    results[e]["NES_ci95"]=[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
    v2=B11[e][~np.isnan(B11[e])]; results[e]["NES_v11_common"]=float(np.mean([results[e]["T1"][t]["auroc"] for t in common11])) if common11 else float("nan"); results[e]["NES_v11_ci95"]=[float(np.percentile(v2,2.5)),float(np.percentile(v2,97.5))]
deltas={}
for e in ENG:
    for f in ENG:
        if e<f:
            d=B[e]-B[f]; d=d[~np.isnan(d)]
            deltas["%s-%s"%(e,f)]=dict(mean=float(d.mean()),ci95=[float(np.percentile(d,2.5)),float(np.percentile(d,97.5))])
            d=B11[e]-B11[f]; d=d[~np.isnan(d)]
            deltas["v11 %s-%s"%(e,f)]=dict(mean=float(d.mean()),ci95=[float(np.percentile(d,2.5)),float(np.percentile(d,97.5))])
json.dump(dict(results=results,deltas=deltas),open(H+"scores_%s.json"%("_".join(ENG)),"w"),indent=1,default=lambda x:None if x!=x else x)
f3=lambda x:"nan" if x!=x else "%.3f"%x
lines=[]
lines.append("| engine | n | NES (types: %s) | 95%% CI |"%", ".join(common))
lines.append("|---|---|---|---|")
for e in ENG: r=results[e]; lines.append("| %s | %d | %s | %s to %s |"%(e,r["n_scored"],f3(r["NES_common"]),f3(r["NES_ci95"][0]),f3(r["NES_ci95"][1])))
lines.append("\nNES-v1.1 (AMENDMENT after first results; drug universe = every drug that is a T1 truth anywhere in the held-out set, engine-independent)\n")
lines.append("| engine | NES-v1.1 | 95% CI | drug AUROC v1.1 |"); lines.append("|---|---|---|---|")
for e in ENG: r=results[e]; lines.append("| %s | %s | %s to %s | %s |"%(e,f3(r["NES_v11_common"]),f3(r["NES_v11_ci95"][0]),f3(r["NES_v11_ci95"][1]),f3(r["T1"]["drug_v11"]["auroc"])))
lines.append("\nT1 AUROC / precision / recall (threshold 0.30); n_pos = positive (consult,item) pairs\n")
lines.append("| type | n_pos | "+" | ".join("%s AUROC | %s P | %s R"%(e,e,e) for e in ENG)+" |")
lines.append("|---|---|"+"---|"*(3*len(ENG)))
for t in ("drug","test","procedure","admission","next_visit"):
    lines.append("| %s | %d | "%(t,results[ENG[0]]["T1"][t]["n_pos"])+" | ".join("%s | %s | %s"%(f3(results[e]["T1"][t]["auroc"]),f3(results[e]["T1"][t]["precision"]),f3(results[e]["T1"][t]["recall"])) for e in ENG)+" |")
lines.append("\nT0 precision / recall / F1 (threshold 0.30)\n")
lines.append("| type | n_true | "+" | ".join("%s P | %s R | %s F1"%(e,e,e) for e in ENG)+" |")
lines.append("|---|---|"+"---|"*(3*len(ENG)))
for t in ("drug","test","procedure","referral","admission"):
    lines.append("| %s | %d | "%(t,results[ENG[0]]["T0"][t]["n_true"])+" | ".join("%s | %s | %s"%(f3(results[e]["T0"][t]["precision"]),f3(results[e]["T0"][t]["recall"]),f3(results[e]["T0"][t].get("f1",float("nan")))) for e in ENG)+" |")
lines.append("\nPaired bootstrap NES differences (patients resampled)\n")
for k,v in deltas.items(): lines.append("- %s: %s (95%% CI %s to %s)"%(k,f3(v["mean"]),f3(v["ci95"][0]),f3(v["ci95"][1])))
lines.append("\nNext-visit diagnosis ICD-10 3-char recall (descriptive): "+"; ".join("%s %d/%d"%(e,results[e]["next_dx_icd3_recall"]["hit"],results[e]["next_dx_icd3_recall"]["total"]) for e in ENG))
txt="\n".join(lines); print(txt)
if a.out: open(a.out,"w").write(txt+"\n")
