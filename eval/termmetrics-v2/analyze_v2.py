import sys,os,json,collections,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
OUT=os.path.dirname(os.path.abspath(__file__))+"/"
ENG=["saaras","saaras_fill","mini","mini_ctc_base","ft_v2_nohint","ft_v2_hint"]
rows=[json.loads(l) for l in open(OUT+"rows_v2.jsonl")]
v1=json.load(open(os.path.expanduser("~/oc/fable/heldout-labels-20261205/term_boot_final.json")))
uids=sorted({r["uid"] for r in rows}); ui={u:i for i,u in enumerate(uids)}; n=len(uids)
TYPES=["drug","dx","test","proc"]
def arr(sel,eng,key="m_full",cov=False):
    a=np.zeros(n); b=np.zeros(n)
    for r in rows:
        if not sel(r): continue
        if cov and not r["cov"][eng]: continue
        b[ui[r["uid"]]]+=1; a[ui[r["uid"]]]+=r[key][eng]
    return a,b
B=2000; rng=np.random.default_rng(7); IDX=rng.integers(0,n,size=(B,n))
def boot(a,b):
    p=a.sum()/max(1,b.sum()); s=a[IDX].sum(1); t=b[IDX].sum(1); x=np.where(t>0,s/np.maximum(t,1),np.nan)
    lo,hi=np.nanpercentile(x,[2.5,97.5]); return p,lo,hi,int(b.sum())
def bootd(a1,b1,a2,b2):
    d=a1.sum()/max(1,b1.sum())-a2.sum()/max(1,b2.sum())
    x=a1[IDX].sum(1)/np.maximum(b1[IDX].sum(1),1)-a2[IDX].sum(1)/np.maximum(b2[IDX].sum(1),1)
    lo,hi=np.percentile(x,[2.5,97.5]); return d,lo,hi
res={"consults":n,"recall":{},"recall_by_type":{},"recall_covered":{},"ablation":{},"fir_nondecoy":{},"fir_decoy":{},"paired":{},"paired_by_type":{},"v1":{}}
pos=lambda r:r["kind"]=="pos"
for e in ENG:
    a,b=arr(pos,e); res["recall"][e]=boot(a,b)
    res["recall_by_type"][e]={t:boot(*arr(lambda r,t=t:pos(r) and r["type"]==t,e)) for t in TYPES}
    res["recall_covered"][e]=boot(*arr(pos,e,cov=True))
    res["ablation"][e]={c:float(arr(pos,e,"m_"+c)[0].sum()/arr(pos,e,"m_"+c)[1].sum()) for c in ("term_only","term+heard","full")}
    res["fir_nondecoy"][e]=boot(*arr(lambda r:r["kind"]=="neg" and r["ok"] and r["role"]!="decoy",e))
    res["fir_decoy"][e]=boot(*arr(lambda r:r["kind"]=="neg" and r["ok"] and r["role"]=="decoy",e))
    res["v1"][e]=v1[e]
for ref in ("saaras_fill","mini_ctc_base"):
    for e in ENG:
        if e==ref: continue
        a1,b1=arr(pos,e); a2,b2=arr(pos,ref)
        res["paired"]["%s-minus-%s"%(e,ref)]=bootd(a1,b1,a2,b2)
        res["paired_by_type"]["%s-minus-%s"%(e,ref)]={t:bootd(*arr(lambda r,t=t:pos(r) and r["type"]==t,e),*arr(lambda r,t=t:pos(r) and r["type"]==t,ref)) for t in TYPES}
def f(x): return float(x) if not isinstance(x,(list,tuple,np.ndarray)) else [float(y) for y in x]
json.dump(res,open(OUT+"term_metrics_v2.json","w"),indent=1,default=f)
L=["# term_metrics v2 (held-out, %d consults, consult-level bootstrap B=2000, 95%% CI)"%n,"","## Recall overall","| engine | n pos | v2 recall [CI] | v1 recall [CI] | v2 recall, covered windows only | v2 term-only | v2 +heard_as | rank v2 | rank v1 |","|---|---|---|---|---|---|---|---|---|"]
r2=sorted(ENG,key=lambda e:-res["recall"][e][0]); r1=sorted(ENG,key=lambda e:-v1[e]["recall"])
for e in ENG:
    p,lo,hi,N=res["recall"][e]; c=res["recall_covered"][e]; A=res["ablation"][e]
    L.append("| %s | %d | %.3f [%.3f, %.3f] | %.3f [%.3f, %.3f] | %.3f (n=%d) | %.3f | %.3f | %d | %d |"%(e,N,p,lo,hi,v1[e]["recall"],*v1[e]["recall_ci"],c[0],c[3],A["term_only"],A["term+heard"],r2.index(e)+1,r1.index(e)+1))
L+=["","## Recall by term type (v2) [CI]","| engine | "+" | ".join(TYPES)+" |","|---|"+"---|"*len(TYPES)]
for e in ENG: L.append("| %s | "%e+" | ".join("%.3f [%.3f, %.3f] n=%d"%tuple(res["recall_by_type"][e][t]) for t in TYPES)+" |")
L+=["","## Paired recall differences (engine minus reference), consult-level paired bootstrap","| pair | diff [CI] | v1 diff [CI] |","|---|---|---|"]
for k,v in res["paired"].items():
    e,ref=k.split("-minus-"); v1k=v1.get("diff",{}).get(k)
    L.append("| %s | %+.3f [%+.3f, %+.3f] | %s |"%(k,*v,("%+.3f [%+.3f, %+.3f]"%tuple(v1k)) if v1k else "n/a (not in v1)"))
L+=["","## Paired differences by type","| pair | "+" | ".join(TYPES)+" |","|---|"+"---|"*len(TYPES)]
for k,v in res["paired_by_type"].items(): L.append("| %s | "%k+" | ".join("%+.3f [%+.3f, %+.3f]"%tuple(v[t]) for t in TYPES)+" |")
L+=["","## False insertion (negatives >=5 key chars, non-generic; whole-transcript match)","| engine | non-decoy absent terms: rate [CI] (n) | decoy-only canaries: rate [CI] (n) | v1 FIR (unfiltered) |","|---|---|---|---|"]
for e in ENG:
    a=res["fir_nondecoy"][e]; d=res["fir_decoy"][e]
    L.append("| %s | %.3f [%.3f, %.3f] (%d) | %.3f [%.3f, %.3f] (%d) | %.3f |"%(e,*a[:3],a[3],*d[:3],d[3],v1[e]["fir"]))
open(OUT+"term_metrics_v2.md","w").write("\n".join(L)+"\n"); print("\n".join(L))
