import json,os,re,sys,random,collections
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
from rapidfuzz import fuzz
U=[json.loads(l) for l in open(W+"data/utts.jsonl")]
LX=json.load(open(W+"data/lexicon_v1.json"))["global"]
CLW=set(w for w,c in LX["generic"])|set(w for w,c in LX["inv"])|set(w for w,c in LX["brand"])|set(w for w,c in LX["dx"] if len(w)>=6)
cache={}
for l in open(W+"data/xlit_cache.jsonl"): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
S=[(u["lang"],s,u["id"]) for u in U for s in u["slots"] if s.get("clin")]
print("clin slots",len(S),"distinct words",len({s["word"] for _,s,_ in S}))
inlex=[x for x in S if x[1]["word"] in CLW]; print("slots whose word is in lexicon (clinical):",len(inlex),"=%.1f%%"%(100*len(inlex)/len(S)))
print("most common slot words",collections.Counter(s["word"] for _,s,_ in S).most_common(25))
# does top-1 equal the 1-best cache form (the v1 transliteration)?
eq=sum(1 for l,s,_ in S if cache.get((s["word"],l))==s["native"]); print("top1 == v1 xlit form: %d/%d"%(eq,len(S)))
# romanized-Indic words turned into slots (not English): heuristic - word not in an English list -> use xlit_top3 words like aagide
EN=set(open("/usr/share/dict/words").read().lower().split()) if os.path.exists("/usr/share/dict/words") else set()
if EN: ro=[x for x in S if x[1]["word"] not in EN and x[1]["word"] not in CLW]; print("slot words neither English-dict nor lexicon (romanised Indic / ASR junk?):",len(ro),collections.Counter(s["word"] for _,s,_ in ro).most_common(15))
# form spread: how different are forms 2/3 from form 1
sp=[fuzz.ratio(s["native"],s["english"]) for _,s,_ in S]; import numpy as np; print("fuzz(form1,form2) pcts 10/50/90",np.percentile(sp,[10,50,90]))
rs=random.Random(11); smp=rs.sample(inlex,10)
for l,s,i in smp: print(l,s["word"],"|",s["native"],"|",s["english"],"|",s["alt"])
print("--- 5 random non-lexicon slots")
for l,s,i in rs.sample([x for x in S if x[1]["word"] not in CLW],5): print(l,s["word"],"|",s["native"],"|",s["english"],"|",s["alt"])
