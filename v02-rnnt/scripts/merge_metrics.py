import json,re,collections,sys
sys.path.insert(0,__file__.rsplit("/",1)[0]); from common import *
LAT=re.compile(r"[A-Za-z]")
def c(t): return collections.Counter(re.sub(r"[^a-z]","",x.lower()) for x in t.split() if LAT.search(x))
for tag,f in (("v1","data/window_decisions_v1.jsonl"),("v2","data/window_decisions.jsonl")):
    D=[json.loads(l) for l in open(W+f)]; out={}
    for scope,sel in (("splice_changed",lambda d:d["decision"]=="splice" and d["changed"]),("all_changed",lambda d:d["changed"])):
        n=dup=0
        for d in D:
            if not sel(d): continue
            n+=1; cf,cs,cn=c(d["final"]),c(d["saaras"]),c(d["neon"] or "")
            if any(w and cf[w]>max(cs[w],cn[w]) for w in cf): dup+=1
        out[scope]={"windows":n,"with_duplicate":dup}
    out["decisions"]=dict(collections.Counter(d["decision"] for d in D)); out["changed"]=sum(d["changed"] for d in D); out["canary_discards"]=sum(d["decision"]=="discard_canary" for d in D)
    print(tag,json.dumps(out))
