"""Post-hoc analyses on the held-out set with FROZEN rules (no rule changed after seeing results). Disclosed as post-hoc in NORM-RESULTS.md.
A) agreement-WER of ft_v2 consult transcripts vs Saaras text on en-IN consults (pseudo-reference), raw/lock/norm/both. B) decode-time lock: forced-language CPU re-decode of mis-routed IC segments."""
import sys,os,json,random,collections
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__))+"/"; sys.path.insert(0,HERE); sys.argv=[sys.argv[0]]
import run_eval as RE
from norm import normalise as N
import tm2
from tm2 import Words,hyp_words
import jiwer
from transformers import WhisperTokenizer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
enorm=EnglishTextNormalizer(WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo").english_spelling_normalizer)
R=json.load(open(HERE+"out/results.json")); common=R["common"]; en=[u for u in common if RE.CL[u]=="en"]
def tf(segs,u,cond):
    lk,nm=RE.CONDS[cond]; out=[]
    for s in segs:
        t=s.get("text") or ""
        if lk or nm: t=N.apply(t,lang=RE.CL[u],seg_lang=s.get("lang"),lock=bool(lk),norm=bool(nm))
        out.append(dict(s,text=t))
    return out
def boot(vals,B=1000):
    rnd=random.Random(7); us=list(vals); res=[]
    for _ in range(B):
        s=[rnd.choice(us) for _ in us]; e=sum(vals[u][0] for u in s); n=sum(vals[u][1] for u in s); res.append(e/n)
    res.sort(); return res[25],res[974]
OUT={"A":{},"B":{}}
for e in ("ft_v2_hint","ft_v2_nohint"):
    for cond in RE.CONDS:
        v={}
        for u in en:
            ref=enorm(" ".join(s["text"] for s in sorted(RE.segs_of("saaras_fill",u),key=lambda s:s["start"]))).strip()
            hyp=enorm(" ".join(s["text"] for s in sorted(tf(RE.segs_of(e,u),u,cond),key=lambda s:s["start"]))).strip()
            n=len(ref.split())
            if not n: continue
            v[u]=((n if not hyp else (lambda x:x.substitutions+x.insertions+x.deletions)(jiwer.process_words(ref,hyp))),n)
        tot=sum(a for a,b in v.values())/sum(b for a,b in v.values()); lo,hi=boot(v); OUT["A"]["%s|%s"%(e,cond)]=[tot,lo,hi,len(v)]
        # non-Latin word share
        nl=tw=0
        for u in en:
            for s in tf(RE.segs_of(e,u),u,cond):
                for w in (s["text"] or "").split():
                    tw+=1; nl+=(N.wscript(N.split_punct(w)[1] or "a") not in ("Latin",None))
        OUT["A"]["%s|%s"%(e,cond)].append(nl/max(1,tw)); print("A",e,cond,OUT["A"]["%s|%s"%(e,cond)],flush=True)
# ---- B forced decode
F_=json.load(open(HERE+"work/forced_nohint.json")) if os.path.exists(HERE+"work/forced_nohint.json") else {}
C_=json.load(open(HERE+"work/cpuorig_nohint.json")) if os.path.exists(HERE+"work/cpuorig_nohint.json") else {}
affected=[u for u in common if u in F_ and u in C_]
def variant_segs(u,src):
    segs=RE.segs_of("ft_v2_nohint",u)
    if src=="raw": return segs
    D=(F_ if src=="forced" else C_)[u]
    return [dict(s,text=D[str(i)]) if str(i) in D else s for i,s in enumerate(segs)]
def agg(us,src,cond):
    pn=pd=dn=dd=0; per={}
    for u in us:
        segs=variant_segs(u,src); lk,nm=RE.CONDS[cond]; o=[]
        for s in segs:
            t=s.get("text") or ""
            if lk or nm: t=N.apply(t,lang=RE.CL[u],seg_lang=s.get("lang"),lock=bool(lk),norm=bool(nm))
            o.append({"start":s["start"],"end":s["end"],"text":t})
        per[u]=RE.score_words(Words(hyp_words(o)),u,None)
    return per
def rate(per,us,k):
    n=sum(sum(per[u][k]) for u in us); d=sum(len(per[u][k]) for u in us); return n/d if d else float("nan")
def bd(p1,p0,us,k,B=1000):
    rnd=random.Random(7); r=[]
    for _ in range(B):
        s=[rnd.choice(us) for _ in us]; a=rate(p1,s,k)-rate(p0,s,k)
        if a==a: r.append(a)
    r.sort(); return rate(p1,us,k)-rate(p0,us,k),r[int(.025*len(r))],r[int(.975*len(r))-1]
if affected:
    P={(src,c):agg(affected,src,c) for src in ("raw","cpuorig","forced") for c in ("raw","both")}
    for k in P: print("B",k,"recall",round(rate(P[k],affected,0),3),"decoy",round(rate(P[k],affected,1),4),flush=True)
    OUT["B"]={"n_consults":len(affected),"segments_forced":sum(len(v) for u,v in F_.items() if u in affected),
      "recall":{"%s|%s"%k:rate(v,affected,0) for k,v in P.items()},"decoy":{"%s|%s"%k:rate(v,affected,1) for k,v in P.items()},
      "d_forced_vs_cpuorig_recall":bd(P[("forced","raw")],P[("cpuorig","raw")],affected,0),"d_forced_vs_cpuorig_both_recall":bd(P[("forced","both")],P[("cpuorig","both")],affected,0),
      "d_cpuorig_vs_raw_recall":bd(P[("cpuorig","raw")],P[("raw","raw")],affected,0),"d_forced_vs_raw_recall":bd(P[("forced","raw")],P[("raw","raw")],affected,0),
      "d_forced_vs_cpuorig_decoy":bd(P[("forced","raw")],P[("cpuorig","raw")],affected,1)}
json.dump(OUT,open(HERE+"out/extra.json","w")); print("EXTRA_DONE")
