import json,os,re,sys,random,collections
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *; from seglib import load_segments
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
F=os.path.expanduser("~/oc/fable/"); OUT=F+"refute-sttft-v2-20261205/"
D=[json.loads(l) for l in open(W+"data/window_decisions.jsonl")]
WS={json.loads(l)["wid"]:json.loads(l) for l in open(W+"data/windows.jsonl")}
idx={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
hf=json.load(open(F+"nextevent-v2-20261205/heldout_full.json")); print("heldout_full patient∩index",len({r["patient_key"] for r in hf}&{i["patient_key"] for i in idx.values()}),"uid∩",len({r["consult_uid"] for r in hf}&set(idx)))
print(collections.Counter(d["decision"] for d in D))
print("changed",sum(d["changed"] for d in D),"splice unchanged",sum(1 for d in D if d["decision"]=="splice" and not d["changed"]))
LAT=re.compile(r"[A-Za-z]")
def latfrac(t): a=len(LAT.findall(t)); return a/max(1,len(re.sub(r"\s","",t)))
# Latin-dominant Saaras windows
lw=[d for d in D if latfrac(d["saaras"])>0.6]
print("latin-dominant saaras windows",len(lw),collections.Counter(d["decision"] for d in lw))
# splice duplicates: final has a Latin word count > saaras count AND > neon count
dup=0;dupw=[]
for d in D:
    if d["decision"]!="splice" or not d["changed"]: continue
    c=lambda t: collections.Counter(re.sub(r"[^a-z]","",x.lower()) for x in t.split() if LAT.search(x))
    cf,cs,cn=c(d["final"]),c(d["saaras"]),c(d["neon"] or "")
    ex=[w for w in cf if w and cf[w]>max(cs[w],cn[w])]
    if ex: dup+=1; dupw.append((d["wid"],ex))
print("splice windows where a Latin word appears more often than in BOTH saaras and neon:",dup); print(dupw[:8])
# insertions (not overwrite) in splice: final word count - saaras word count
ins=[len(d["final"].split())-len(d["saaras"].split()) for d in D if d["decision"]=="splice" and d["changed"]]
print("splice word-count delta dist",collections.Counter(ins).most_common(8))
# splice overwrites: which saaras words got overwritten by a latin word (positionally aligned when count equal)
ow=[]
for d in D:
    if d["decision"]!="splice" or not d["changed"]: continue
    a=d["saaras"].split(); b=d["final"].split()
    if len(a)==len(b):
        for x,y in zip(a,b):
            if x!=y: ow.append((d["lang"],x,y))
random.Random(3).shuffle(ow); print("overwrites sample (saaras->final):"); [print("  ",o) for o in ow[:25]]
# replaced windows: neighbour-alignment test
seg_cache={}
def segs(uid):
    if uid not in seg_cache: seg_cache[uid]=load_segments(idx[uid]["saaras"],retag=True)
    return seg_cache[uid]
rep=[d for d in D if d["decision"]=="replace"]
mis=[];stats=[]
for d in rep:
    w=WS[d["wid"]]; s=segs(d["uid"]); k0,k1=w["k0"],w["k1"]
    prev=" ".join(x["text"] for x in s[max(0,k0-2):k0]); nxt=" ".join(x["text"] for x in s[k1+1:k1+3])
    own=fuzz.partial_ratio(d["neon"],d["saaras"]); 
    # head/tail of neon (first/last 25%) vs neighbours
    n=d["neon"]; q=max(8,len(n)//4); head,tail=n[:q],n[-q:]
    hp=fuzz.partial_ratio(head,prev) if prev else 0; hs=fuzz.partial_ratio(head,d["saaras"]); tn=fuzz.partial_ratio(tail,nxt) if nxt else 0; ts=fuzz.partial_ratio(tail,d["saaras"])
    full=1-Levenshtein.normalized_distance(n,d["saaras"])
    stats.append(full)
    if (hp>hs+15) or (tn>ts+15): mis.append((d["wid"],round(hp),round(hs),round(tn),round(ts)))
import numpy as np
print("replace: full-char similarity pcts 10/50/90",np.percentile(stats,[10,50,90]).round(2))
print("replace windows whose head/tail match a NEIGHBOUR segment better than own Saaras by >15:",len(mis),mis[:10])
# length ratio dist
lr=[len(re.sub(r"\s","",d["neon"]))/max(1,len(re.sub(r"\s","",d["saaras"]))) for d in rep]
print("replace len ratio pcts 5/50/95",np.percentile(lr,[5,50,95]).round(2),"n>1.5",sum(x>1.5 for x in lr),"n<0.67",sum(x<0.67 for x in lr))
# 20 random replaced
rs=random.Random(20261205).sample(rep,20)
with open(OUT+"sample20_replaced.txt","w") as f:
    for d in rs: f.write("=== %s %s dur %.1f ratio %s\nSAARAS: %s\nNEON:   %s\n\n"%(d["wid"],d["lang"],d["dur"],d.get("nonclin_edit_ratio"),d["saaras"],d["neon"]))
json.dump([d["wid"] for d in rs],open(OUT+"sample20_wids.json","w"))
