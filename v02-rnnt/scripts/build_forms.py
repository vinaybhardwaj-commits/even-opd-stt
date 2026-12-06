"""F15: corpus spelling table. For each Latin word (w,lang) that is transliterated: the first form is the Indic spelling Saaras or Neon actually wrote for that word elsewhere in the corpus (most frequent token that fuzzy-matches (>=85) one of the generated IndicXlit forms, freq>=2); generated forms are fallback. Writes data/form_table.json {"w|lang":[form1,form2,...]} with provenance counts."""
import os,sys,json,re,collections,unicodedata
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import load_segments
from rapidfuzz import fuzz,process
RANGES={"kn":(0x0C80,0x0CFF),"hi":(0x0900,0x097F),"te":(0x0C00,0x0C7F)}
def lang_of(t):
    for l,(lo,hi) in RANGES.items():
        if t and all(lo<=ord(ch)<=hi for ch in t): return l
    return None
def toks(text):
    for t in text.split():
        t="".join(ch for ch in t if unicodedata.category(ch)[0] in "LM"); 
        if t:
            l=lang_of(t)
            if l: yield l,t
V={l:collections.Counter() for l in RANGES}
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]
for i in idx:
    try:
        for s in load_segments(i["saaras"],retag=True):
            for l,t in toks(s["text"]): V[l][t]+=1
    except Exception as e: print("skip",i["consult_uid"],str(e)[:60])
for l in open(W+"data/window_decisions_v1.jsonl"):
    d=json.loads(l)
    if d["neon"]:
        for l_,t in toks(d["neon"]): V[l_][t]+=1
print({l:(len(c),sum(c.values())) for l,c in V.items()})
cache={}
for l in open(W+"data/xlit_cache.jsonl"): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
X3={}
for l in open(W+"data/xlit_top3.jsonl"):
    r=json.loads(l); X3[(r["w"],r["lang"])]=[o for o in r["outs"] if o and not re.search(r"[A-Za-z]",o)]
OVR={("heart","hi"):"हार्ट",("heart","kn"):"ಹಾರ್ಟ್",("heart","te"):"హార్ట్",("headache","hi"):"हेडेक",("headache","kn"):"ಹೆಡೇಕ್",("headache","te"):"హెడేక్",
     ("okay","hi"):"ओके",("okay","kn"):"ಓಕೆ",("okay","te"):"ఓకే",("sir","hi"):"सर",("sir","kn"):"ಸರ್",("sir","te"):"సర్",("ok","hi"):"ओके",("ok","kn"):"ಓಕೆ",("ok","te"):"ఓకే"}   # obvious generator errors (heart->hurt, sir->head, headache, okay)
keys=set(X3)|set(cache); out={}; prov=collections.Counter()
vl={l:list(c) for l,c in V.items()}
for (w,l) in sorted(keys):
    if l not in V or (len(w)<4 and (w,l) not in OVR): continue
    gen=[]
    for f in ([cache.get((w,l))] if cache.get((w,l)) else [])+X3.get((w,l),[]):
        if f and f not in gen and not re.search(r"[A-Za-z]",f): gen.append(f)
    hit=collections.Counter()
    for f in gen[:1]:                                   # match the top-1 generated form only, same length +-2: a fuzzier match pulls in other words (first -> result)
        for tok,sc,_ in process.extract(f,vl[l],scorer=fuzz.ratio,score_cutoff=88,limit=40):
            if abs(len(tok)-len(f))<=2: hit[tok]=V[l][tok]
    ranked=[t for t,c in hit.most_common() if c>=2]
    forms=[]
    if (w,l) in OVR: forms.append(OVR[(w,l)]); prov["override"]+=1
    if ranked: forms.append(ranked[0]) if ranked[0] not in forms else None; prov["corpus"]+=1
    else: prov["generated_only"]+=1
    for f in ranked[1:3]+gen:
        if f not in forms: forms.append(f)
    if forms: out[w+"|"+l]={"forms":forms[:4],"corpus_top":ranked[0] if ranked else None,"corpus_n":hit[ranked[0]] if ranked else 0}
json.dump(out,open(W+"data/form_table.json","w"),ensure_ascii=False)
print(len(out),dict(prov))
for w in ("heart","headache","okay","sugar","tablet","paracetamol","thyroid","sir","normal"):
    for l in ("hi","kn","te"): print(w,l,out.get(w+"|"+l,{}).get("forms"),out.get(w+"|"+l,{}).get("corpus_n"))
