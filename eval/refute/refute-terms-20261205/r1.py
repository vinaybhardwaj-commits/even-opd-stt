import os,sys,json,re,collections,unicodedata,hashlib
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/"); sys.path.insert(0,W+"scripts")
SRC=os.environ.get("TMSRC",W+"scripts/term_metrics.py")
src=open(SRC).read(); src=src[:src.index("res={}")]
g={"__file__":W+"scripts/term_metrics.py","__name__":"tm"}; exec(compile(src,"tm","exec"),g)
labs,W_,common,engines,roman,H,load=[g[k] for k in "labs W_ common engines roman H load".split()]
from rapidfuzz import fuzz
def best(term,words,lo=None,hi=None):
    t=re.sub(r"\(.*?\)"," ",term); tw=[roman(x,"en") for x in re.findall(r"[A-Za-z]{3,}",t)]
    key="".join(tw); n=len(tw)
    ws=[(tm,w) for tm,w in words if (lo is None or lo<=tm<=hi)]
    b=(0,"",None)
    for k in range(max(1,n-1),n+2):
        for a in range(0,max(1,len(ws)-k+1)):
            seg=ws[a:a+k]; cand="".join(w for _,w in seg); s=fuzz.ratio(key,cand)
            if s>b[0]: b=(s,cand,seg[0][0] if seg else None)
    return b,key
pos=[(u,r) for u in common for r in labs[u] if r["train_use"]=="positive"]
neg=[(u,r) for u in common for r in labs[u] if r["train_use"] in ("negative","negative_confirmed")]
print("common",len(common),"pos",len(pos),"neg",len(neg),"types",collections.Counter(r["type"] for u,r in pos))
mode=os.environ.get("MODE","table")
if mode=="table":
  for thr in (72,80,85):
    for win in (10,20,30,60,None):
      row=[]
      for e in engines:
        tp=0
        for u,r in pos:
          lo,hi=(r["t_sec"]-win,r["t_sec"]+win) if win else (None,None)
          (s,c,t),k=best(r["term"],W_[e][u],lo,hi); tp+=s>=thr
        fi=sum(best(r["term"],W_[e][u])[0][0]>=thr for u,r in neg)
        row.append("%s=%d/%d fi=%d/%d"%(e,tp,len(pos),fi,len(neg)))
      print("thr",thr,"win",win," | ".join(row),flush=True)
elif mode=="dump":
  out=[]
  for i,(u,r) in enumerate(pos):
    d=dict(i=i,u=u[:6],src=H[u].get("saaras_mode"),lang=H[u].get("lang"),term=r["term"],aliases=r.get("aliases"),t=r["t_sec"],heard=r.get("heard_as"),tconf=r.get("time_conflict"),sources=r.get("term_sources"))
    for e in engines:
      (s,c,t),k=best(r["term"],W_[e][u],r["t_sec"]-20,r["t_sec"]+20); d[e]=(s,c,None if t is None else round(t-r["t_sec"],1))
      (s2,c2,t2),_=best(r["term"],W_[e][u]); d[e+"_any"]=(s2,c2,None if t2 is None else round(t2-r["t_sec"],1))
    out.append(d)
  json.dump(out,open(os.path.expanduser("~/oc/fable/refute-terms-20261205/dump.json"),"w"),ensure_ascii=False,indent=0)
  for d in out:
    print(d["i"],d["u"],d["lang"],d["term"],"t=",d["t"],"heard=",d["heard"],"| "+" | ".join("%s:%s"%(e[:8],d[e]) for e in engines))
