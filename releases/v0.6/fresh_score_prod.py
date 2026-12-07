"""Fresh v06 set (91 consults, c1_uids89.txt): tm2 and frozen SAcal (sweep.mk(5,7,2): tm2 OR Latin edit<=1 / vowel-fold exact OR consonant skeleton exact>=5, edit<=1>=7 OR spelled acronyms exact) for C1plain, C1hints, saaras.
Word loading copied from ~/oc/fable/modal-20261206/v06/score_v06_roundC1.py (read-only). Distances = refuteC1/scripts/sa_score2.py dists(). Consult bootstrap seed 7, B=2000. Negatives = eval_v06 'negatives' strings (whole consult), FIR."""
import os,sys,json,bisect,collections,re
import numpy as np
sys.dont_write_bytecode=True
F=os.path.expanduser("~/oc/fable/"); sys.path.insert(0,F+"termmetrics-v2-20261206")
import tm2
from tm2 import *
from rapidfuzz.distance import Levenshtein
src=open(F+"v05-20261206/refuteC1/scripts/sa_score2.py").read()
exec(src[src.index("import re as _re"):src.index("def match_all")])   # skel, SK, _SK, LN, acr, dists
V6=F+"v05-pool-20261206/v06/"; W=F+"modal-20261206/v06/"
CONS={"C1plain":"/home/eta/oc/fable/v05-20261206/release06/out/P1/P1/%s.json","C1hints":"/home/eta/oc/fable/v05-20261206/release06/out/P1h/P1h/%s.json"}
def window_words(e,r):
    p=CONS[e]%r["consult_uid"]; return hyp_words(json.load(open(p))["segments"]) if os.path.exists(p) else None
def saaras_words(r):
    p=W+"saaras/%s.json"%r["consult_uid"]
    if not os.path.exists(p): return None
    cum=[0.0]
    for w in r["windows"]: cum.append(cum[-1]+w["dur"])
    def orig(tc):
        k=max(0,min(len(r["windows"])-1,bisect.bisect_right(cum,tc)-1)); w=r["windows"][k]; return w["t0"]+min(max(tc-cum[k],0.0),w["dur"])
    tw=[]
    for s in json.load(open(p))["segments"]:
        ws=(s.get("text") or "").split()
        if not ws: continue
        a,b=orig(s["start"]),orig(max(s["end"],s["start"])); d=(b-a)/len(ws)
        for i,x in enumerate(ws):
            ro=tm2.roman(x)
            if ro: tw.append((a+i*d,ro,x))
    return tw
def sacal(t,D):
    if t: return True
    for (l1,l2,d1,d2,dg,ls,ds,ac) in D:
        if not ac:
            if (l1>=6 and d1<=1) or (l2>=5 and d2==0) or (ls>=5 and ds==0) or (ls>=7 and ds<=1): return True
        elif ls>=2 and ds==0: return True
    return False
ENG=["C1plain","C1hints","saaras"]
C1U={l.strip() for l in open(W+"c1_uids89.txt") if l.strip()}
rows=[json.loads(l) for l in open(V6+"eval_v06.jsonl")]; rows=[r for r in rows if r["consult_uid"] in C1U]
print("consults in set",len(rows))
recs=[]
for r in rows:
    if r["canary"]: continue
    Wd={}
    for e in ENG:
        tw=saaras_words(r) if e=="saaras" else window_words(e,r); Wd[e]=Words(tw) if tw is not None else None
    _SK.clear()
    def m(V,lo,hi):
        return {e:None if Wd[e] is None else (lambda t:{"tm2":t,"SAcal":sacal(t,dists(V,Wd[e],lo,hi))})(bool(decide(score_variants(V,Wd[e],lo,hi)))) for e in ENG}
    for c in r["refs"]:
        if not (c["confirmed"] and c["t_sec"] is not None) or not any(len(x)>=1 for x in toks(c["term"])): continue
        V=variants({"term":c["term"],"heard_as":c["heard_as"],"aliases":[]},True,True)
        if V: recs.append({"uid":r["consult_uid"],"kind":"pos","type":c["type"],"m":m(V,c["t_sec"]-20,c["t_sec"]+20)})
    for t in r.get("negatives") or []:
        V=variants({"term":t,"heard_as":"","aliases":[]},True,True)
        if V and any(len(x)>=1 for x in toks(t)): recs.append({"uid":r["consult_uid"],"kind":"neg","type":None,"m":m(V,None,None)})
json.dump(recs,open("/home/eta/oc/fable/v05-20261206/release06/out/fresh_rows_prod.json","w"))
pos=[x for x in recs if x["kind"]=="pos"]; uids=sorted({x["uid"] for x in pos}); ui={u:i for i,u in enumerate(uids)}; n=len(uids)
IDX=np.random.default_rng(7).integers(0,n,size=(2000,n))
print("consults with positives",n,"positives",len(pos),"negatives",sum(x["kind"]=="neg" for x in recs))
def arr(e,M,sel=lambda x:True,need=None):
    a=np.zeros(n);b=np.zeros(n)
    for x in pos:
        if not sel(x) or x["m"][e] is None or (need and x["m"][need] is None): continue
        b[ui[x["uid"]]]+=1; a[ui[x["uid"]]]+=x["m"][e][M]
    return a,b
def boot(a,b):
    x=np.where(b[IDX].sum(1)>0,a[IDX].sum(1)/np.maximum(b[IDX].sum(1),1),np.nan); return (a.sum()/max(1,b.sum()),*np.nanpercentile(x,[2.5,97.5]),int(b.sum()))
def bootd(e1,e2,M,sel=lambda x:True):
    a1,b1=arr(e1,M,sel,e2);a2,b2=arr(e2,M,sel,e1); x=a1[IDX].sum(1)/np.maximum(b1[IDX].sum(1),1)-a2[IDX].sum(1)/np.maximum(b2[IDX].sum(1),1)
    return (a1.sum()/max(1,b1.sum())-a2.sum()/max(1,b2.sum()),*np.nanpercentile(x,[2.5,97.5]))
drug=lambda x:x["type"]=="drug"
for M in ("tm2","SAcal"):
    print("==",M)
    for e in ENG:
        neg=[x["m"][e][M] for x in recs if x["kind"]=="neg" and x["m"][e] is not None]
        print("  %-8s recall %.3f [%.3f, %.3f] n=%d | drug %.3f [%.3f, %.3f] n=%d | FIR(neg) %.4f n=%d"%(e,*boot(*arr(e,M)),*boot(*arr(e,M,drug)),np.mean(neg),len(neg)))
    for e1 in ("C1plain","C1hints"):
        print("  %s - saaras: all %+.3f [%+.3f, %+.3f] | drug %+.3f [%+.3f, %+.3f]"%(e1,*bootd(e1,"saaras",M),*bootd(e1,"saaras",M,drug)))
    c=collections.Counter((x["m"]["C1plain"][M],x["m"]["saaras"][M]) for x in pos); print("  C1only",c[(True,False)],"Sonly",c[(False,True)])
