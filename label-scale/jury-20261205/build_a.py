import json,collections,os,statistics,hashlib
import lexmod
R=lexmod.R; W=os.path.expanduser("~/oc/fable/jury-20261205")
rows=[json.loads(l) for l in open(W+"/labels_snapshot.jsonl")]
PLAN={e["consult_uid"]:e for e in json.load(open(R+"/labelrun-v2-20261205/plan.json"))}
ho=set(l.split("\t")[0] for l in open(R+"/nextevent-v2-20261205/heldout600.tsv"))
by=collections.defaultdict(list)
st=collections.Counter()
for r in rows:
    if not r["complete"]: st["incomplete"]+=1; continue
    if r["exclude_reason"] in ("dup","same_patient_decoy"): st["skip_"+r["exclude_reason"]]+=1; continue
    ms=[(m,r[m+"_spoken"],r[m+"_t_sec"],r[m+"_heard_as"]) for m in ("hydrogen","neon","carbon") if r[m+"_spoken"] is not None]
    sp=[x[1] for x in ms]
    reasons=[]
    if "unsure" in sp: reasons.append("unsure")
    if "yes" in sp and "no" in sp: reasons.append("split")
    if r["time_conflict"]: reasons.append("time_conflict")
    if r["canary_hit"] and "yes" in sp: reasons.append("canary_hit")
    if not reasons: st["agree"]+=1; continue
    ts=[x[2] for x in ms if x[1] in ("yes","unsure") and x[2] is not None]
    if not ts: st["no_time"]+=1; continue
    by[r["consult_uid"]].append((r,reasons,ms,ts))
    st["dispute_rows"]+=1
spans=[]
for u,L in by.items():
    # cluster by time
    pts=sorted(((min(ts),r,reasons,ms,ts) for r,reasons,ms,ts in L),key=lambda x:x[0])
    groups=[]
    for p in pts:
        if groups and p[0]-groups[-1][-1][0]<=10: groups[-1].append(p)
        else: groups.append([p])
    for g in groups:
        centre=statistics.median(p[0] for p in g)
        t0=max(0,centre-8); t1=centre+11
        cands={}
        reasons=set()
        for _,r,rs,ms,ts in g:
            reasons|=set(rs)
            key=r["term"]
            c=cands.setdefault(key,dict(word=r["term"],type=r["type"],in_history=r.get("role")=="signed" and False,by="L",heard=set(),role=r["role"],models={},aliases=set(r.get("aliases") or [])))
            for m,sp,t,ha in ms:
                c["models"][m]=sp
                if ha: c["heard"].add(ha)
        cl=[dict(word=c["word"],type=c["type"],heard=sorted(c["heard"]),in_history=False,by="L",canon=lexmod.norm(c["word"]),role=c["role"],models=c["models"],aliases=sorted(c["aliases"])[:12]) for c in cands.values()]
        spans.append(dict(span_id="a-"+hashlib.sha1(f"{u}{int(centre)}".encode()).hexdigest()[:10],kind="label",heldout=u in ho,consult_uid=u,patient_key=g[0][1].get("patient_key"),lang=None,
            t0=round(t0,1),t1=round(t1,1),candidates=cl,reasons=sorted(reasons),source=g[0][1]["source"],set=g[0][1]["set"],item=g[0][1]["item"],versions={}))
with open(W+"/spans_a.jsonl","w") as f:
    for s in spans: f.write(json.dumps(s,ensure_ascii=False)+"\n")
print(dict(st),"spans_a",len(spans),"consults",len(by),collections.Counter(r for s in spans for r in s["reasons"]),collections.Counter(c["type"] for s in spans for c in s["candidates"]),"heldout",sum(s["heldout"] for s in spans))
