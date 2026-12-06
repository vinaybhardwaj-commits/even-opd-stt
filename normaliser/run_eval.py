"""Score raw / +lock / +norm / +both on the 572 held-out consults, ONCE (rules frozen). Engines: ft_v2_hint, ft_v2_nohint, saaras_fill (consult-level, tm2 recall+decoy),
Whisper EN v0.1 windows (ft_a0 decodes of hf_best_fp16; WER vs Saaras-English reference, recall, decoy). Identical normaliser for every engine.
usage: run_eval.py [--limit N] (limit = smoke only, not for results)   writes out/results.json and work/subs_*.jsonl (transcript text: stays on t4)"""
import os,sys,json,re,csv,random,collections,time,argparse
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__))+"/"; sys.path.insert(0,HERE)
from norm import normalise as N
import tm2
from tm2 import Words,variants,score_variants,decide,toks,dfreq,FORMS,TAILS,vkeys,hyp_words,saaras_segs,engine_path
from multiprocessing import Pool
ap=argparse.ArgumentParser(); ap.add_argument("--limit",type=int,default=0); ap.add_argument("--out",default=HERE+"out/results.json"); a=ap.parse_args()
F=tm2.FABLE; Hd=F+"whisperft-20261206/"
H={r["consult_uid"]:r for r in tm2.tsv(tm2.NV2+"heldout600.tsv")}; held=set(H)
CL={u:(r["lang"].split("-")[0] if r["lang"]!="none" else None) for u,r in H.items()}
ENG=["ft_v2_hint","ft_v2_nohint","saaras_fill"]
CONDS={"raw":(0,0),"lock":(1,0),"norm":(0,1),"both":(1,1)}
labs=collections.defaultdict(list)
for l in open(F+"heldout-labels-20261205/merged_labels.jsonl"):
    r=json.loads(l)
    if r["consult_uid"] in held and r.get("complete") and not r.get("canary_hit"): labs[r["consult_uid"]].append(r)
GENERIC={"blood","urine","xray","ray","scan","function","pressure","sugar","report","routine","complete","count","profile","test","tests","tb","mri","ct","usg","candid","omit","pan","examination","serum","level","total"}
def generic(term):
    tk=[x.lower() for x in toks(term) if x.lower() not in FORMS and x.lower() not in TAILS]
    return (not tk) or all(x in GENERIC or dfreq(x)>=tm2.DF_STOP for x in tk)
def negok(r):
    V=variants({"term":r["term"],"heard_as":"","aliases":[]}); return bool(V) and len(vkeys(V[0])[0])>=5 and not generic(r["term"])
common=[u for u in labs if all(engine_path(e,u,H) for e in ENG)]
if a.limit: common=common[:a.limit]
overlap_ids=json.load(open(F+"whisperft-ctx-20261206/out/refute/lb-refute-data/heldout_windows_in_train.json"))
OV_UIDS={x[1] for x in overlap_ids}; OV_WIN={x[0] for x in overlap_ids}
def segs_of(e,u):
    p=engine_path(e,u,H)
    if e.startswith("saaras"): return [dict(s,lang=None) for s in saaras_segs(p)]
    return json.load(open(p))["segments"]
def transform(args):
    e,u,cond=args; lk,nm=CONDS[cond]; segs=segs_of(e,u); out=[]; log=[]
    for s in segs:
        t=s.get("text") or ""
        if lk or nm: t=N.apply(t,lang=CL[u],seg_lang=s.get("lang"),lock=bool(lk),norm=bool(nm),log=log)
        out.append({"start":s["start"],"end":s["end"],"text":t})
    return (e,u,cond,out,log)
def score_words(wd,u,P):
    pos=[];neg=[]
    for r in labs[u]:
        tu=r["train_use"]
        if tu=="positive":
            if r["t_sec"] is None or not any(toks(r["term"])): continue
            V=variants(r,True,True)
            if V: pos.append(int(bool(decide(score_variants(V,wd,r["t_sec"]-20,r["t_sec"]+20)))))
        elif tu in("negative","negative_confirmed"):
            if not toks(r["term"]) or not negok(r): continue
            V=variants(r,True,True)
            if V: neg.append(int(bool(decide(score_variants(V,wd)))))
    return pos,neg
if __name__=="__main__":
    t0=time.time(); jobs=[(e,u,c) for e in ENG for u in common for c in CONDS]
    per={}  # (e,cond)->{u:(pos,neg)}
    nsub=collections.defaultdict(collections.Counter); sf={}
    with Pool(10) as pool:
        for k,(e,u,cond,segs,log) in enumerate(pool.imap_unordered(transform,jobs,chunksize=4)):
            wd=Words(hyp_words(segs)); per.setdefault((e,cond),{})[u]=score_words(wd,u,None)
            for x in log: nsub[(e,cond)][x["rule"]]+=1
            if cond=="both":
                f=sf.setdefault(e,open(HERE+"work/subs_%s.jsonl"%e,"w")); [f.write(json.dumps(dict(x,uid=u),ensure_ascii=False)+"\n") for x in log]
            if k%300==0: print(k,len(jobs),round(time.time()-t0),"s",flush=True)
    for f in sf.values(): f.close()
    # ---- Whisper EN windows
    import jiwer
    from transformers import WhisperTokenizer
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    tok=WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo"); enorm=EnglishTextNormalizer(tok.english_spelling_normalizer)
    W=[json.loads(l) for l in open(Hd+"data/heldout_eval.jsonl") if l.strip()]; assert all(o["uid"] in held for o in W)
    hyp={}
    for l in open(F+"whisperft-ctx-20261206/out/ft_a0.jsonl"):
        r=json.loads(l); hyp[r["id"]]=r["hyp"]
    W=[o for o in W if o["id"] in hyp]
    if a.limit: W=[o for o in W if o["uid"] in set(common)]
    wuids=sorted({o["uid"] for o in W}); byu=collections.defaultdict(list)
    for o in W: byu[o["uid"]].append(o)
    wres={}
    for cond,(lk,nm) in CONDS.items():
        wlog=[]; per_u={}
        for u in wuids:
            timed=[]; werE=werN=0
            for o in byu[u]:
                h=hyp[o["id"]] or ""
                if lk or nm: h=N.apply(h,lang="en",seg_lang="en",lock=bool(lk),norm=bool(nm),log=wlog)
                ws=h.split()
                if ws:
                    d=(o["s1"]-o["s0"])/len(ws)
                    for i,w in enumerate(ws):
                        rm=tm2.roman(w)
                        if rm: timed.append((o["s0"]+(i+.5)*d,rm,w))
                r=enorm(o["text"]).strip()
                if r:
                    hh=enorm(h).strip(); n=len(r.split())
                    err=n if not hh else (lambda x:x.substitutions+x.insertions+x.deletions)(jiwer.process_words(r,hh))
                    if o["id"] in OV_WIN: ov=(err,n)
                    werE+=err; werN+=n
            pos,neg=score_words(Words(timed),u,None)
            # window-level overlap-excluded WER
            eE=eN=0
            for o in byu[u]:
                if o["id"] in OV_WIN: continue
                h=hyp[o["id"]] or ""
                if lk or nm: h=N.apply(h,lang="en",seg_lang="en",lock=bool(lk),norm=bool(nm))
                r=enorm(o["text"]).strip()
                if r:
                    hh=enorm(h).strip(); n=len(r.split()); err=n if not hh else (lambda x:x.substitutions+x.insertions+x.deletions)(jiwer.process_words(r,hh)); eE+=err; eN+=n
            per_u[u]=(pos,neg,werE,werN,eE,eN)
        wres[cond]=per_u
        for x in wlog: nsub[("whisper_en",cond)][x["rule"]]+=1
    json.dump({"per":{"%s|%s"%k:v for k,v in per.items()},"whisper":wres,"nsub":{"%s|%s"%k:dict(v) for k,v in nsub.items()},"common":common,"wuids":wuids,"ov_uids":sorted(OV_UIDS),"lang":{u:CL[u] for u in common}},open(a.out,"w"))
    print("EVAL_DONE",round(time.time()-t0),"s")
