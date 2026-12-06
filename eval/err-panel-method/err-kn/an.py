import sys,os,json,collections
sys.path.insert(0,os.path.expanduser("~/oc/fable/termmetrics-v2-20261206/")); sys.dont_write_bytecode=True
from tm2 import *
H={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
kn={u for u,r in H.items() if r["lang"]=="kn-IN"}
ENG=["saaras_fill","ft_v2_nohint","ft_v2_hint"]
labs=collections.defaultdict(list)
for l in open(FABLE+"heldout-labels-20261205/merged_labels.jsonl"):
    r=json.loads(l)
    if r["consult_uid"] in kn and r.get("complete") and not r.get("canary_hit"): labs[r["consult_uid"]].append(r)
rows=[];nc=0
for u in labs:
    if not all(engine_path(e,u,H) for e in ENG): continue
    nc+=1
    W={e:Words(load_words(e,u,H)) for e in ENG}
    for r in labs[u]:
        tu=r["train_use"]
        if tu=="positive":
            if r["t_sec"] is None: continue
            lo,hi=r["t_sec"]-20,r["t_sec"]+20
            V=variants(r,True,True)
            if not V: continue
            rec=dict(uid=u,kind="pos",type=r["type"],term=r["term"],t=r["t_sec"],heard_as=r.get("heard_as"),min=H[u]["minutes"])
            for e in ENG:
                m=bool(decide(score_variants(V,W[e],lo,hi))); a,b=W[e].rng(lo,hi)
                rec[e]=dict(m=m,nw=b-a,txt=" ".join(W[e].orig[a:b]))
                # script mix
            rows.append(rec)
        elif tu in("negative","negative_confirmed"):
            V=variants(r,True,True)
            if not V: continue
            rows.append(dict(uid=u,kind="neg",type=r["type"],term=r["term"],**{e:dict(m=bool(decide(score_variants(V,W[e])))) for e in ENG}))
json.dump(rows,open("rows_kn.json","w"),ensure_ascii=False)
print("consults",nc,"rows",len(rows))
P=[r for r in rows if r["kind"]=="pos"]; print("pos",len(P),collections.Counter(r["type"] for r in P))
for e in ENG: print(e,"hit",sum(r[e]["m"] for r in P),"nowords",sum(r[e]["nw"]==0 for r in P if not r[e]["m"]))
N=[r for r in rows if r["kind"]=="neg"]
for e in ENG: print(e,"neg matched",sum(r[e]["m"] for r in N),"/",len(N))
