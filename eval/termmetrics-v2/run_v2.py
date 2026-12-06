"""term_metrics v2: scores every engine on the held-out label rows with the v2 matcher. Writes per-row results (rows_v2.jsonl: uids and engine booleans only, no transcript text) and term_metrics_v2.{json,md}."""
import sys,os,json,collections,random,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tm2 import *
OUT=os.path.dirname(os.path.abspath(__file__))+"/"
ENG=["saaras","saaras_fill","mini","mini_ctc_base","ft_v2_nohint","ft_v2_hint"]
held=heldout_uids() if False else {r["consult_uid"] for r in tsv(NV2+"heldout600.tsv")}
H={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
labs=collections.defaultdict(list)
for l in open(FABLE+"heldout-labels-20261205/merged_labels.jsonl"):
    r=json.loads(l)
    if r["consult_uid"] in held and r.get("complete") and not r.get("canary_hit"): labs[r["consult_uid"]].append(r)
common=[u for u in labs if all(engine_path(e,u,H) for e in ENG)]
print("consults",len(common),flush=True)
GENERIC={"blood","urine","xray","ray","scan","function","pressure","sugar","report","routine","complete","count","profile","test","tests","tb","mri","ct","usg","candid","omit","pan","examination","serum","level","total"}
def generic(term):
    tk=[x.lower() for x in toks(term) if x.lower() not in FORMS and x.lower() not in TAILS]
    if not tk: return True
    return all(x in GENERIC or dfreq(x)>=DF_STOP for x in tk)
def negok(r):
    k=vkeys(variants({"term":r["term"],"heard_as":"","aliases":[]})[0])[0] if variants({"term":r["term"],"heard_as":"","aliases":[]}) else ""
    return len(k)>=5 and not generic(r["term"])
CFG={"full":(True,True),"term+heard":(False,True),"term_only":(False,False)}
rows=[]; t0=time.time()
for ui,u in enumerate(common):
    W={e:Words(load_words(e,u,H)) for e in ENG}
    for r in labs[u]:
        tu=r["train_use"]
        if tu=="positive":
            if r["t_sec"] is None or not any(len(x)>=1 for x in toks(r["term"])): continue
            lo,hi=r["t_sec"]-20,r["t_sec"]+20
            rec={"uid":u,"kind":"pos","type":r["type"],"term":r["term"]}
            for cfg,(al,he) in CFG.items():
                V=variants(r,al,he)
                if not V: break
                for e in ENG:
                    rec.setdefault("m_"+cfg,{})[e]=bool(decide(score_variants(V,W[e],lo,hi)))
            else:
                rec["cov"]={e:(lambda a,b:b>a)(*W[e].rng(lo,hi)) for e in ENG}
                rows.append(rec)
        elif tu in("negative","negative_confirmed"):
            if not any(len(x)>=1 for x in toks(r["term"])): continue
            V=variants(r,True,True)
            if not V: continue
            rec={"uid":u,"kind":"neg","type":r["type"],"term":r["term"],"role":r["role"],"ok":bool(negok(r)),"m_full":{e:bool(decide(score_variants(V,W[e]))) for e in ENG}}
            rows.append(rec)
    if ui%25==0: print(ui,len(rows),round(time.time()-t0),"s",flush=True)
with open(OUT+"rows_v2.jsonl","w") as f:
    for x in rows: f.write(json.dumps(x,ensure_ascii=False)+"\n")
print("rows",len(rows),flush=True)
