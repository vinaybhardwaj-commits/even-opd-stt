"""Build out/NORM-RESULTS.md from out/results.json (consult-level bootstrap, 1000 resamples, seed 7)."""
import json,random,sys,os,collections
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__))+"/"
R=json.load(open(HERE+(sys.argv[1] if len(sys.argv)>1 else "out/results.json")))
CONDS=["raw","lock","norm","both"]; ENG=["ft_v2_hint","ft_v2_nohint","saaras_fill"]
per={tuple(k.split("|")):v for k,v in R["per"].items()}; WH=R["whisper"]; OV=set(R["ov_uids"]); LANG=R["lang"]
def agg(get,us):
    n=d=0
    for u in us:
        a,b=get(u); n+=a; d+=b
    return n/d if d else float("nan")
def boot(fn,us,B=1000):
    rnd=random.Random(7); out=[]
    for _ in range(B):
        s=fn([rnd.choice(us) for _ in us])
        if s==s: out.append(s)
    out.sort(); return (out[int(.025*len(out))],out[int(.975*len(out))-1]) if out else (float("nan"),)*2
def cell(fn,us):
    v=fn(us); lo,hi=boot(fn,us); return v,lo,hi
def fmt(c): return "%.3f [%.3f, %.3f]"%c
def fmtd(c): return "%+.3f [%+.3f, %+.3f]"%c
def getter(e,cond,kind):
    d=per[(e,cond)]
    return (lambda u:(sum(d[u][0]),len(d[u][0]))) if kind=="rec" else (lambda u:(sum(d[u][1]),len(d[u][1])))
def wgetter(cond,kind):
    d=WH[cond]
    if kind=="rec": return lambda u:(sum(d[u][0]),len(d[u][0]))
    if kind=="dec": return lambda u:(sum(d[u][1]),len(d[u][1]))
    if kind=="wer": return lambda u:(d[u][2],d[u][3])
    if kind=="werx": return lambda u:(d[u][4],d[u][5])
def delta(g1,g0,us):
    f=lambda s:agg(g1,s)-agg(g0,s); v=f(us); lo,hi=boot(f,us); return v,lo,hi
L=[]; P=L.append
common=R["common"]; wus=R["wuids"]
subsets={"held-out set":common,"excl. consults with overlap windows":[u for u in common if u not in OV]}
for lg in ("en","kn","hi","te"): subsets["lang "+lg]=[u for u in common if LANG[u]==lg]
P("# NORM-RESULTS: script lock + clinical normaliser, held-out scored once with frozen rules\n")
P("Model that served this lane: Sonnet 5.5. Held-out consults scored: %d (512 of the 572 held-out consults have complete labels and all three consult engines). Bootstrap = consults resampled, 1000x, 95%% CI in brackets, seed 7. Rules, thresholds and lexicon were fixed on train/dev text only before this run (see Method).\n"%len(common))
P("Conditions: raw = engine output as is; +lock = script lock (post-decode); +norm = clinical normaliser; +both = lock then norm. The identical code ran on every engine (Saaras included).\n")
for name,us in subsets.items():
    P("## Consult engines, %s (n=%d consults)\n"%(name,len(us)))
    P("| engine | cond | recall (tm2) | decoy rate | Δrecall vs raw | Δdecoy vs raw |"); P("|---|---|---|---|---|---|")
    for e in ENG:
        for c in CONDS:
            rec=cell(lambda s,e=e,c=c:agg(getter(e,c,"rec"),s),us); dec=cell(lambda s,e=e,c=c:agg(getter(e,c,"dec"),s),us)
            if c=="raw": dr=dd="-"
            else: dr=fmtd(delta(getter(e,c,"rec"),getter(e,"raw","rec"),us)); dd=fmtd(delta(getter(e,c,"dec"),getter(e,"raw","dec"),us))
            P("| %s | %s | %s | %s | %s | %s |"%(e,c,fmt(rec),fmt(dec),dr,dd))
    P("")
P("WER is not reported for the consult engines: held-out consults carry only term labels, no full reference transcript, and Saaras is the only reference candidate (it would score itself). WER is reported for the English Whisper windows below.\n")
for nm,gw in (("all %d English windows' consults"%len(wus),wus),("excl. 81 overlap windows (WER) / consults owning them (recall, decoy)",None)):
    P("## Whisper EN v0.1 (hf_best_fp16, no-prompt decode ft_a0), %s\n"%nm)
    us=wus if gw is not None else [u for u in wus if u not in OV]
    P("WER reference = Saaras v4 English text (as in the ctx lane); it is a pseudo-reference, so WER measures agreement with Saaras. n=%d consults.\n"%len(us))
    P("| cond | WER | recall (tm2) | decoy rate | ΔWER vs raw | Δrecall vs raw | Δdecoy vs raw |"); P("|---|---|---|---|---|---|---|")
    wk="wer" if gw is not None else "werx"
    for c in CONDS:
        w=cell(lambda s,c=c:agg(wgetter(c,wk),s),us); rec=cell(lambda s,c=c:agg(wgetter(c,"rec"),s),us); dec=cell(lambda s,c=c:agg(wgetter(c,"dec"),s),us)
        if c=="raw": ds=("-",)*3
        else: ds=(fmtd(delta(wgetter(c,wk),wgetter("raw",wk),us)),fmtd(delta(wgetter(c,"rec"),wgetter("raw","rec"),us)),fmtd(delta(wgetter(c,"dec"),wgetter("raw","dec"),us)))
        P("| %s | %s | %s | %s | %s | %s | %s |"%(c,fmt(w),fmt(rec),fmt(dec),*ds))
    P("")
P("## Fairness: does the gain exist only for us?\n")
P("Δrecall vs raw, held-out set (CI excludes 0 = significant at 95%):\n"); P("| engine | Δrecall +norm | Δrecall +lock | Δrecall +both |"); P("|---|---|---|---|")
for e in ENG:
    P("| %s | %s |"%(e," | ".join(fmtd(delta(getter(e,c,"rec"),getter(e,"raw","rec"),common)) for c in ("norm","lock","both"))))
P("\n## Substitution counts (all held-out windows)\n"); P("| engine|cond | rule counts |"); P("|---|---|")
for k,v in sorted(R["nsub"].items()): P("| %s | %s |"%(k,", ".join("%s=%d"%x for x in sorted(v.items()))))
open(HERE+"out/NORM-RESULTS.md","w").write("\n".join(L)+"\n"); print("\n".join(L[:60]))
