import jl,lexmod,json,os,csv,glob,re,collections,sys,time
from concurrent.futures import ThreadPoolExecutor
R=lexmod.R; W=jl.W
WIN=18.0
ho=list(csv.DictReader(open(R+"/nextevent-v2-20261205/heldout600.tsv"),delimiter="\t"))
mini_ok=set(os.path.basename(p)[:-5] for p in glob.glob(R+"/nextevent-20261205/mini_tx/*.json"))
rows=[r for r in ho if r["saaras_path"] and os.path.exists(r["saaras_path"]) and r["consult_uid"] in mini_ok]
LIMIT=int(sys.argv[1]) if len(sys.argv)>1 else 10**9
rows=rows[:LIMIT]
hist={}
for hp in (R+"/nextevent-v2-20261205/history.jsonl",R+"/nextevent-20261205/history.jsonl"):
    for l in open(hp):
        h=json.loads(l); hist[h["consult_uid"]]=h
L,alias=lexmod.build(); words=list(L)
print("lexicon words",len(words),"alias keys",len(alias),"consults",len(rows),flush=True)
def segs_saaras(r):
    d=json.load(open(r["saaras_path"]))
    s=[(x["extras"]["clip_t0_s"],x["extras"]["clip_t1_s"],x["text"]) for x in d["segments"] if x.get("text","").strip()]
    tr=sorted(glob.glob(os.path.dirname(r["saaras_path"])+"/translate.sarvam-saaras-v4*.json"),key=os.path.getmtime)
    e=[]
    if tr:
        dt=json.load(open(tr[-1]))
        e=[(x["extras"]["clip_t0_s"],x["extras"]["clip_t1_s"],x["text"]) for x in dt["segments"] if x.get("text","").strip()]
    return s,e
def segs_mini(u):
    d=json.load(open(R+f"/nextevent-20261205/mini_tx/{u}.json"))
    return [(x["start"],x["end"],x["text"]) for x in d["segments"] if x.get("text","").strip()],d.get("audio_sec")
def win_text(segs,a,b):
    out=[]
    for s,e,t in segs:
        ov=min(e,b)-max(s,a)
        if ov>=min(1.5,0.3*(e-s)) : out.append(t)
    return " ".join(out)
def prep(r):
    u=r["consult_uid"]
    s,e=segs_saaras(r); m,dur=segs_mini(u)
    s_rom=jl.translit_segments([x[2] for x in s]); m_rom=jl.translit_segments([x[2] for x in m])
    return u,dict(s=s,e=e,m=m,s_rom=s_rom,m_rom=m_rom,dur=dur or max([x[1] for x in s+m]+[0]))
t0=time.time()
D={}
with ThreadPoolExecutor(8) as ex:
    for i,(u,d) in enumerate(ex.map(prep,rows)):
        D[u]=d
        if i%20==0: print("prep",i,round(time.time()-t0),"s spent",round(jl.spent_inr(),1),flush=True)
# df filter over all Latin-ish text
df=collections.Counter()
for u,d in D.items():
    seen=set()
    for txt in [x[2] for x in d["e"]]+d["s_rom"]+d["m_rom"]+[x[2] for x in d["s"]]+[x[2] for x in d["m"]]:
        for tok in lexmod.tokens(txt):
            m=lexmod.match(tok,L,words) if len(tok)>=4 and not lexmod.common(tok) else None
            if m and not lexmod.common(m[0]): seen.add(m[0])
    df.update(seen)
dfdrop=frozenset(w for w,c in df.items() if c>0.2*len(D))
print("dfdrop",len(dfdrop),sorted(dfdrop)[:40],flush=True)
spans=[]; stats=collections.Counter()
for r in rows:
    u=r["consult_uid"]; d=D[u]; h=hist.get(u,{})
    hw=set()
    for m in h.get("prior_medications",[]):
        for x in m.get("drugs",[]): hw|=set(lexmod.norm(x).split())
    for x in h.get("current_medications_120d",[]): hw|=set(lexmod.norm(x).split())
    for m in h.get("prior_tests",[]):
        for x in m.get("tests",[]): hw|=set(lexmod.norm(x).split())
    keep=frozenset(hw)
    # windows
    t=0.0
    while t<d["dur"]:
        a,b=t,min(t+WIN,d["dur"]); t+=WIN
        S_native=win_text(d["s"],a,b); S_en=win_text(d["e"],a,b)
        S_rom=win_text([(x[0],x[1],d["s_rom"][i]) for i,x in enumerate(d["s"])],a,b)
        M_native=win_text(d["m"],a,b); M_rom=win_text([(x[0],x[1],d["m_rom"][i]) for i,x in enumerate(d["m"])],a,b)
        if not S_native.strip() or not M_native.strip(): stats["nocover"]+=1; continue
        dS=lexmod.detect(S_rom+" "+S_en+" "+S_native,L,words,dfdrop,keep)
        dM=lexmod.detect(M_rom+" "+M_native,L,words,dfdrop,keep)
        ks=set(dS)|set(dM)
        # merge equivalent words across sets
        cands=[]
        for w in sorted(ks):
            for c in cands:
                if lexmod.equiv(w,c["word"],alias): c["members"].append(w); break
            else: cands.append(dict(word=w,members=[w]))
        disputed=[]
        for c in cands:
            inS=any(m in dS for m in c["members"]); inM=any(m in dM for m in c["members"])
            if inS!=inM: disputed.append((c,inS,inM))
        if not disputed: stats["agree_or_none"]+=1; continue
        cl=[]
        for c,inS,inM in disputed:
            typ=L[c["word"]]["type"]
            heard=sorted({(dS.get(m) or dM.get(m))[0] for m in c["members"]})
            cl.append(dict(word=c["word"],type=typ,heard=heard,in_history=any(m in hw for m in c["members"]),by=("S" if inS else "")+("M" if inM else ""),canon=L[c["word"]]["canon"]))
        stats["disputed"]+=1
        spans.append(dict(span_id=f"b-{u[:8]}-{int(a)}",kind="transcript",heldout=True,consult_uid=u,patient_key=r["patient_key"],lang=r["lang"],
            t0=round(max(0,a-1),1),t1=round(min(d["dur"],b+1),1),candidates=cl,
            versions=dict(saaras_native=S_native[:1500],saaras_en=S_en[:1500],saaras_rom=S_rom[:1500],mini_native=M_native[:1500],mini_rom=M_rom[:1500]),
            a=round(a,1),b=round(b,1)))
with open(W+"/spans_b.jsonl","w") as f:
    for s in spans: f.write(json.dumps(s,ensure_ascii=False)+"\n")
print("spans_b",len(spans),dict(stats),"drug-spans",sum(any(c["type"]=="drug" for c in s["candidates"]) for s in spans),"test-spans",sum(all(c["type"]=="test" for c in s["candidates"]) for s in spans),"spent",round(jl.spent_inr(),1))
