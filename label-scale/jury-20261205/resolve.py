# stage 2: deterministic resolution from jury_raw.jsonl -> jury.jsonl + agreement stats
import json,os,collections,itertools
import jl,lexmod
W=jl.W
spans={}
for l in open(W+"/spans.jsonl"):
    s=json.loads(l); spans[s["span_id"]]=s
raw={}
for l in open(W+"/jury_raw.jsonl"):
    r=json.loads(l)
    if "tally" in r and r["span_id"] in spans: raw[r["span_id"]]=r
out=[]; st=collections.Counter(); reasons=collections.Counter()
for sid,r in raw.items():
    s=spans[sid]; cl=s["candidates"]; tally=r["tally"]
    judge=r.get("sarvam_judge") or {}; ctx=r.get("context") or {}
    states=[]; why=[]
    for c,t in zip(cl,tally):
        x=t["state"]
        if x=="yes":
            if any(lexmod.norm(d)==lexmod.norm(c["word"]) or lexmod.equiv(d,c["word"],{}) for d in judge.get("disputes",[])): x="open"; why.append("sarvam_disputes")
            elif any(lexmod.norm(d)==lexmod.norm(c["word"]) or lexmod.equiv(d,c["word"],{}) for d in ctx.get("objections",[])): x="open"; why.append("context_objects")
        elif x=="open": why.append("no_quorum")
        states.append(x)
    settled=all(x in("yes","no") for x in states)
    rec=dict(span_id=sid,consult_uid=s["consult_uid"],kind=s["kind"],heldout=s["heldout"],t0=s["t0"],t1=s["t1"],
        status="settled" if settled else "unresolved",
        clusters=[dict(word=c["word"],type=c["type"],state=x,yes=t["yes"],no=t["no"],unsure=t["unsure"]) for c,x,t in zip(cl,states,tally)],
        reasons=sorted(set(why)),sarvam_judge=judge.get("status"),context=ctx.get("status"),
        voters_used=[n for n,v in r["voters"].items() if "votes" in v and not v.get("decoy_hit")],
        decoy_hits=[n for n,v in r["voters"].items() if v.get("decoy_hit")],voter_errors=[n for n,v in r["voters"].items() if "error" in v])
    out.append(rec); st[rec["status"]]+=1
    st[("ho" if s["heldout"] else "tr")+"_"+rec["status"]]+=1
    for w in set(why): reasons[w]+=1
with open(W+"/jury.jsonl","w") as f:
    for r in out: f.write(json.dumps(r,ensure_ascii=False)+"\n")
# agreement matrix: cluster-level yes/not-yes agreement between voters
names=["hydrogen","neon","carbon","voxtral","saaras","mini"]
agree=collections.defaultdict(lambda:[0,0]); dh=collections.Counter(); runs=collections.Counter()
for sid,r in raw.items():
    V=r["voters"]
    for n,v in V.items():
        if "votes" in v: runs[n]+=1; dh[n]+=bool(v.get("decoy_hit"))
    for a,b in itertools.combinations(names,2):
        va,vb=V.get(a,{}),V.get(b,{})
        if "votes" in va and "votes" in vb:
            for x,y in zip(va["votes"],vb["votes"]):
                agree[(a,b)][1]+=1; agree[(a,b)][0]+=((x=="yes")==(y=="yes"))
mat={f"{a}~{b}":dict(agree=round(v[0]/v[1],3),n=v[1]) for (a,b),v in agree.items()}
json.dump(dict(counts=dict(st),reasons=dict(reasons),matrix=mat,voter_runs=dict(runs),decoy_hit_rate={n:round(dh[n]/runs[n],3) for n in runs}),open(W+"/jury_stats.json","w"),indent=1)
print(json.dumps(dict(counts=dict(st),reasons=dict(reasons),decoy=dict(dh),runs=dict(runs)),indent=0))
for k,v in sorted(mat.items()): print(k,v)
