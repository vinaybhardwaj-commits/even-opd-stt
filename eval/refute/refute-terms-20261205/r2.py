import os,sys,json,re,collections
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/"); sys.path.insert(0,W+"scripts")
SRC=os.environ.get("TMSRC",W+"scripts/term_metrics.py")
src=open(SRC).read(); src=src[:src.index("res={}")]
g={"__file__":W+"scripts/term_metrics.py","__name__":"tm"}; exec(compile(src,"tm","exec"),g)
labs,W_,common,engines,roman,H,found=[g[k] for k in "labs W_ common engines roman H found".split()]
from rapidfuzz import fuzz
pos=[(u,r) for u in common for r in labs[u] if r["train_use"]=="positive"]
neg=[(u,r) for u in common for r in labs[u] if r["train_use"] in ("negative","negative_confirmed")]
print("SRC",SRC,"common",len(common),"pos",len(pos),"neg",len(neg),flush=True)
# A: exact reproduction with the shipped found()
for e in engines:
    tp=sum(bool(found(r["term"],W_[e][u],r["t_sec"]-20,r["t_sec"]+20)) for u,r in pos); fi=sum(bool(found(r["term"],W_[e][u])) for u,r in neg)
    print("REPRO",e,tp,len(pos),round(tp/len(pos),4),"fi",fi,len(neg),round(fi/len(neg),4),flush=True)
if os.environ.get("ONLY_REPRO"): sys.exit()
def ph(s):
    s=s.lower()
    for a,b in (("ph","f"),("bh","b"),("th","t"),("dh","d"),("kh","k"),("gh","g"),("jh","j"),("ch","c"),("sh","s"),("ck","k"),("q","k"),("x","ks"),("z","j"),("w","v"),("ee","i"),("oo","u"),("y","i")): s=s.replace(a,b)
    s=re.sub(r"c(?=[ei])","s",s).replace("c","k")
    return re.sub(r"(.)\1+",r"\1",s)
def keyof(term): t=re.sub(r"\(.*?\)"," ",term); tw=[roman(x,"en") for x in re.findall(r"[A-Za-z]{3,}",t)]; return "".join(tw),len(tw)
def score(key,n,words,lo,hi,f):
    ws=[w for tm,w in words if lo is None or lo<=tm<=hi]; b=0
    for k in range(max(1,n-1),n+2):
        for a in range(0,max(1,len(ws)-k+1)): b=max(b,fuzz.ratio(f(key),f("".join(ws[a:a+k]))))
    return b
I=lambda s:s
negkeys=[(u,keyof(r["term"])) for u,r in neg]
for thr in (72,80,85):
  for win in (10,20,30,60,None):
    out=[]
    for e in engines:
        tp=0
        for u,r in pos:
            k,n=keyof(r["term"]); lo,hi=(r["t_sec"]-win,r["t_sec"]+win) if win else (None,None); tp+=score(k,n,W_[e][u],lo,hi,I)>=thr
        out.append("%s=%d"%(e,tp))
    fi=[] if win!=20 else ["fi:"+",".join("%s=%d"%(e[:6],sum(score(k,n,W_[e][u],None,None,I)>=thr for u,(k,n) in negkeys if k)) for e in engines)]
    print("GRID thr",thr,"win",win," ".join(out+fi),flush=True)
# phonetic + heard_as variant (positives), phonetic on negatives
for e in engines:
    tp=tpa=0
    for u,r in pos:
        k,n=keyof(r["term"]); s=score(k,n,W_[e][u],r["t_sec"]-20,r["t_sec"]+20,ph)
        ks=[keyof(r["term"])]+([keyof(r["heard_as"])] if r.get("heard_as") else [])
        sa=max(score(k_,n_,W_[e][u],r["t_sec"]-20,r["t_sec"]+20,ph) for k_,n_ in ks if k_)
        tp+=s>=72; tpa+=sa>=72
    fi=sum(score(k,n,W_[e][u],None,None,ph)>=72 for u,(k,n) in negkeys if k)
    print("PHON",e,"term",tp,"term+heard",tpa,"fi",fi,flush=True)
# negative hits listing for saaras and ft_v2_nohint (shipped matcher)
for e in ("saaras","ft_v2_nohint","mini_ctc_base"):
    hits=[r["term"]+"/"+r["train_use"][:5] for u,r in neg if found(r["term"],W_[e][u])]
    print("NEGHITS",e,len(hits),hits,flush=True)
# native words that romanise to nothing (script/lang mismatch etc.)
SCR={"Devanagari":(0x900,0x97F),"Bengali":(0x980,0x9FF),"Gurmukhi":(0xA00,0xA7F),"Gujarati":(0xA80,0xAFF),"Oriya":(0xB00,0xB7F),"Tamil":(0xB80,0xBFF),"Telugu":(0xC00,0xC7F),"Kannada":(0xC80,0xCFF),"Malayalam":(0xD00,0xD7F)}
def scr(w):
    c=collections.Counter(n for ch in w for n,(a,b) in SCR.items() if a<=ord(ch)<=b); return c.most_common(1)[0][0] if c else None
SC=g["SC"]
for e in engines:
    st=collections.Counter()
    for u in common:
        if e.startswith("saaras"):
            t=json.load(open(H[u]["saaras_path"])); segs=[{"text":s["text"],"lang":s.get("lang")} for s in t["segments"] if s.get("extras",{}).get("clip_t0_s") is not None]
        else:
            p={"mini":g["NV1"]+"mini_tx/%s.json","mini_ctc_base":W+"data/ft_tx/ctcbase/%s.json","ft_v2_nohint":W+"data/ft_tx/nohint/%s.json","ft_v2_hint":W+"data/ft_tx/hint/%s.json"}[e]%u
            segs=json.load(open(p))["segments"]
        for s in segs:
            l=((s.get("lang") or H[u].get("lang","en")) or "").split("-")[0]
            for w in (s.get("text") or "").split():
                sc=scr(w)
                if not sc: continue
                st["native"]+=1
                if sc!=SC.get(l,"Devanagari"): st["script_mismatch"]+=1; st["mm_%s_as_%s"%(sc,l)]+=1
    print("SCRIPT",e,dict(st),flush=True)
