"""PRIMARY term-recall report for v0.2: the improved matcher of ~/oc/fable/termmetrics-v2-20261206/tm2.py (script chosen per word's Unicode block, heard_as + aliases, generic-name filter, phonetic matching), imported read-only, applied to the baselines AND v02_ctc / v02_rnnt (data/ft_tx_v02/{ctc,rnnt}/<uid>.json, mini_tx schema).
Same labels, same held-out set, same consult-level bootstrap as the tm2 v2 run (run_v2.py + analyze_v2.py logic, merged here). Writes out/term_metrics_v02_tm2.{md,json}. scripts/term_metrics_v02.py stays as the secondary report.
Env: TM2_LIMIT=n (first n consults, test only), TM2_FAKE_V02=1 (test only: v02_* read the ctcbase transcripts)."""
import sys,os,json,collections,time
sys.dont_write_bytecode=True
TM=os.path.expanduser("~/oc/fable/termmetrics-v2-20261206/"); sys.path.insert(0,TM)
import numpy as np, tm2
from tm2 import *
W3=os.path.expanduser("~/oc/fable/sttft-v3-20261205/"); OUT=W3+"out/"; os.makedirs(OUT,exist_ok=True)
_orig=tm2.engine_path
def engine_path(engine,uid,H):
    if engine in ("v02_ctc","v02_rnnt"):
        p=(SW+"data/ft_tx/ctcbase/%s.json" if os.environ.get("TM2_FAKE_V02") else W3+"data/ft_tx_v02/"+engine[4:]+"/%s.json")%uid
        return p if os.path.exists(p) else None
    return _orig(engine,uid,H)
tm2.engine_path=engine_path; globals()["engine_path"]=engine_path
ENG=["saaras","saaras_fill","mini","mini_ctc_base","ft_v2_nohint","ft_v2_hint","v02_ctc","v02_rnnt"]
held={r["consult_uid"] for r in tsv(NV2+"heldout600.tsv")}; H={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
labs=collections.defaultdict(list)
for l in open(FABLE+"heldout-labels-20261205/merged_labels.jsonl"):
    r=json.loads(l)
    if r["consult_uid"] in held and r.get("complete") and not r.get("canary_hit"): labs[r["consult_uid"]].append(r)
common=sorted(u for u in labs if all(engine_path(e,u,H) for e in ENG))   # one consult set for EVERY engine
if os.environ.get("TM2_LIMIT"): common=common[:int(os.environ["TM2_LIMIT"])]
print("consults",len(common),flush=True); assert common,"no consult has transcripts for every engine"
GENERIC={"blood","urine","xray","ray","scan","function","pressure","sugar","report","routine","complete","count","profile","test","tests","tb","mri","ct","usg","candid","omit","pan","examination","serum","level","total"}
def generic(term):
    tk=[x.lower() for x in toks(term) if x.lower() not in FORMS and x.lower() not in TAILS]
    if not tk: return True
    return all(x in GENERIC or dfreq(x)>=DF_STOP for x in tk)
def negok(r):
    vv=variants({"term":r["term"],"heard_as":"","aliases":[]}); k=vkeys(vv[0])[0] if vv else ""
    return len(k)>=5 and not generic(r["term"])
CFG={"full":(True,True),"term+heard":(False,True),"term_only":(False,False)}
rows=[]; t0=time.time()
for ui,u in enumerate(common):
    Wd={e:Words(load_words(e,u,H)) for e in ENG}
    for r in labs[u]:
        tu=r["train_use"]
        if tu=="positive":
            if r["t_sec"] is None or not any(len(x)>=1 for x in toks(r["term"])): continue
            lo,hi=r["t_sec"]-20,r["t_sec"]+20; rec={"uid":u,"kind":"pos","type":r["type"],"term":r["term"]}; okp=True
            for cfg,(al,he) in CFG.items():
                V=variants(r,al,he)
                if not V: okp=False; break
                for e in ENG: rec.setdefault("m_"+cfg,{})[e]=bool(decide(score_variants(V,Wd[e],lo,hi)))
            if okp: rec["cov"]={e:(lambda a,b:b>a)(*Wd[e].rng(lo,hi)) for e in ENG}; rows.append(rec)
        elif tu in("negative","negative_confirmed"):
            if not any(len(x)>=1 for x in toks(r["term"])): continue
            V=variants(r,True,True)
            if not V: continue
            rows.append({"uid":u,"kind":"neg","type":r["type"],"term":r["term"],"role":r["role"],"ok":bool(negok(r)),"m_full":{e:bool(decide(score_variants(V,Wd[e]))) for e in ENG}})
    if ui%25==0: print(ui,len(rows),round(time.time()-t0),"s",flush=True)
with open(OUT+"rows_v02_tm2.jsonl","w") as f:
    for x in rows: f.write(json.dumps(x,ensure_ascii=False)+"\n")   # uids and booleans only, no transcript text
uids=sorted({r["uid"] for r in rows}); ui_={u:i for i,u in enumerate(uids)}; n=len(uids); TYPES=["drug","dx","test","proc"]
def arr(sel,eng,key="m_full",cov=False):
    a=np.zeros(n); b=np.zeros(n)
    for r in rows:
        if not sel(r): continue
        if cov and not r["cov"][eng]: continue
        b[ui_[r["uid"]]]+=1; a[ui_[r["uid"]]]+=r[key][eng]
    return a,b
B=2000; IDX=np.random.default_rng(7).integers(0,n,size=(B,n))
def boot(a,b):
    p=a.sum()/max(1,b.sum()); x=np.where(b[IDX].sum(1)>0,a[IDX].sum(1)/np.maximum(b[IDX].sum(1),1),np.nan); lo,hi=np.nanpercentile(x,[2.5,97.5]); return p,lo,hi,int(b.sum())
def bootd(a1,b1,a2,b2):
    d=a1.sum()/max(1,b1.sum())-a2.sum()/max(1,b2.sum()); x=a1[IDX].sum(1)/np.maximum(b1[IDX].sum(1),1)-a2[IDX].sum(1)/np.maximum(b2[IDX].sum(1),1); lo,hi=np.percentile(x,[2.5,97.5]); return d,lo,hi
pos=lambda r:r["kind"]=="pos"; res={"consults":n,"recall":{},"by_type":{},"covered":{},"ablation":{},"fir_nondecoy":{},"fir_decoy":{},"paired":{},"paired_by_type":{}}
for e in ENG:
    res["recall"][e]=boot(*arr(pos,e)); res["by_type"][e]={t:boot(*arr(lambda r,t=t:pos(r) and r["type"]==t,e)) for t in TYPES}; res["covered"][e]=boot(*arr(pos,e,cov=True))
    res["ablation"][e]={c:float(arr(pos,e,"m_"+c)[0].sum()/max(1,arr(pos,e,"m_"+c)[1].sum())) for c in CFG}
    res["fir_nondecoy"][e]=boot(*arr(lambda r:r["kind"]=="neg" and r["ok"] and r["role"]!="decoy",e)); res["fir_decoy"][e]=boot(*arr(lambda r:r["kind"]=="neg" and r["ok"] and r["role"]=="decoy",e))
for ref in ("saaras_fill","mini_ctc_base","ft_v2_nohint"):
    for e in ENG:
        if e==ref: continue
        res["paired"]["%s-minus-%s"%(e,ref)]=bootd(*arr(pos,e),*arr(pos,ref))
        res["paired_by_type"]["%s-minus-%s"%(e,ref)]={t:bootd(*arr(lambda r,t=t:pos(r) and r["type"]==t,e),*arr(lambda r,t=t:pos(r) and r["type"]==t,ref)) for t in TYPES}
json.dump(res,open(OUT+"term_metrics_v02_tm2.json","w"),indent=1,default=lambda x:[float(y) for y in x] if isinstance(x,(list,tuple,np.ndarray)) else float(x))
L=["# term_metrics v0.2 (tm2 matcher; held-out, %d consults, consult-level bootstrap B=2000, 95%% CI)"%n,"","Matcher: tm2.py (script per word's Unicode block, heard_as + aliases, generic-name filter, phonetic matching). Secondary report with the v1 matcher: out/term_metrics_v02.md.","","## Recall overall","| engine | n pos | recall [CI] | covered windows only | term-only | +heard_as |","|---|---|---|---|---|---|"]
for e in ENG:
    p,lo,hi,N=res["recall"][e]; c=res["covered"][e]; A=res["ablation"][e]; L.append("| %s | %d | %.3f [%.3f, %.3f] | %.3f (n=%d) | %.3f | %.3f |"%(e,N,p,lo,hi,c[0],c[3],A["term_only"],A["term+heard"]))
L+=["","## Recall by term type [CI]","| engine | "+" | ".join(TYPES)+" |","|---|"+"---|"*len(TYPES)]
for e in ENG: L.append("| %s | "%e+" | ".join("%.3f [%.3f, %.3f] n=%d"%tuple(res["by_type"][e][t]) for t in TYPES)+" |")
L+=["","## Paired recall differences (engine minus reference), consult-level paired bootstrap","| pair | diff [CI] |","|---|---|"]
for k,v in res["paired"].items(): L.append("| %s | %+.3f [%+.3f, %+.3f] |"%(k,*v))
L+=["","## Paired differences by type","| pair | "+" | ".join(TYPES)+" |","|---|"+"---|"*len(TYPES)]
for k,v in res["paired_by_type"].items(): L.append("| %s | "%k+" | ".join("%+.3f [%+.3f, %+.3f]"%tuple(v[t]) for t in TYPES)+" |")
L+=["","## False insertion (negatives >=5 key chars, non-generic; whole-transcript match)","| engine | non-decoy absent terms: rate [CI] (n) | decoy-only canaries: rate [CI] (n) |","|---|---|---|"]
for e in ENG: a=res["fir_nondecoy"][e]; d=res["fir_decoy"][e]; L.append("| %s | %.3f [%.3f, %.3f] (%d) | %.3f [%.3f, %.3f] (%d) |"%(e,*a[:3],a[3],*d[:3],d[3]))
open(OUT+"term_metrics_v02_tm2.md","w").write("\n".join(L)+"\n"); print("TM2_DONE\n"+"\n".join(L[:14]))
