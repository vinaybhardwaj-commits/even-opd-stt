"""v0.3 pool step 1: resolve patient keys for ALL pool consults (clean 452 + unknown 1162), read-only Metabase db13, and classify.
Routes (each validated against Rx on known consults, see validation notes in REPORT):
  R0 existing: targets_clean.tsv patient_keys (individuals-prescriptions._parent_id, sha256[:12])
  R1 rx_direct: individuals-prescriptions.consult_uid = pool uid -> _parent_id
  R2 csr_direct: chart_service_request.service_metadata__consult_uid = pool uid -> individual_uid
  R3 pqm_step: clips index pqm_step_uid -> queue_token_steps -> queue_tokens.metadata INDIVIDUAL_UID (+ step SERVICE_REQUEST_UID -> chart_service_request.individual_uid / service_metadata__consult_uid -> Rx _parent_id)
All keys of a consult are unioned; ANY held-out/test key excludes it. Writes data/pool_keys.json, data/pool_classes.tsv, data/resolve_report.json.  Asserts no held-out uid/patient in 'clean'."""
import sys,os,csv,json,hashlib,collections,datetime as dt
sys.dont_write_bytecode=True
HOME=os.path.expanduser("~"); W=HOME+"/oc/fable/v03-pool-20261206/"; F=HOME+"/oc/fable/"
sys.path.insert(0,HOME+"/dev/eta-lab/studies/2026-09-24-surgery-30")
import mb
H=lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]
def tsv(p): return list(csv.DictReader(open(p,newline=""),delimiter="\t"))
P=F+"saarasv4-pool-20261205/"
rows=tsv(P+"targets_clean.tsv")+tsv(P+"targets_unknown.tsv"); assert len(rows)==1614
R={r["consult_uid"]:r for r in rows}; uids=sorted(R)
man={}
for r in tsv(P+"manifest.tsv"): man[r["consult_uid"]]=r       # last row wins
# ---- held-out / test definitions (identical to sttft-v3 common.py + labelrun-v2 split)
NV2=F+"nextevent-v2-20261205/"; NV1=F+"nextevent-20261205/"; LAB0=F+"labelrun-v2-20261205/"
ho=tsv(NV2+"heldout600.tsv"); held_u={r["consult_uid"] for r in ho}; held_p={r["patient_key"] for r in ho}
for p in (NV2+"heldout_patients600.txt",NV1+"heldout_patients.txt"): held_p|={l.strip() for l in open(p) if l.strip()}
assert len(held_u)==600
split0={r["consult_uid"]:r for r in tsv(LAB0+"split.tsv")}
test_p={r["patient_key"] for r in split0.values() if r["split"]=="test"}
pk_split={}
for r in split0.values(): pk_split.setdefault(r["patient_key"],r["split"])
U2=json.load(open(F+"sttft-v3-20261205/data/universe.json"))      # v0.2 admitted universe (read only)
for u,c in U2.items():
    for p in c["all_patients"]: pk_split.setdefault(p,c["split"])
# ---- clips index (last row per uid)
ix={}
for l in open(HOME+"/eta-data/consult/clips/index.jsonl"):
    if l.strip():
        try: j=json.loads(l)
        except Exception: continue
        ix[j["consult_uid"]]=j
def q(sql):
    c,r,tr=mb.query(sql); assert not tr,"metabase truncated"; return r
def IN(xs): return ",".join("'%s'"%x for x in xs)
keys=collections.defaultdict(lambda: collections.defaultdict(set))     # uid -> route -> set(keys)
for u in uids:
    for k in R[u]["patient_keys"].split(","):
        if k: keys[u]["R0_existing"].add(k)
rx_of={}        # pool uid -> (rx consult uid)
def chunks(l,n=200):
    for i in range(0,len(l),n): yield l[i:i+n]
for ch in chunks(uids):
    for u,pid in q('select consult_uid,_parent_id from "individuals-prescriptions" where consult_uid in (%s) and _parent_id is not null'%IN(ch)): keys[u]["R1_rx_direct"].add(H(pid)); rx_of[u]=u
    for u,ind in q("select service_metadata__consult_uid,individual_uid from chart_service_request where service_metadata__consult_uid in (%s) and individual_uid is not null"%IN(ch)): keys[u]["R2_csr_direct"].add(H(ind))
mapped={}       # pool uid -> consult uid reached through the queue step
stepinfo={}
pq=[u for u in uids if ix.get(u,{}).get("pqm_step_uid")]
inv={ix[u]["pqm_step_uid"]:u for u in pq}
for ch in chunks(list(inv)):
    for s,ti,ci,cc in q("select s.uid,t.metadata->>'INDIVIDUAL_UID',csr.individual_uid,csr.service_metadata__consult_uid from queue_token_steps s left join queue_tokens t on t.uid=s.token_uid left join chart_service_request csr on csr.uid=s.metadata->>'SERVICE_REQUEST_UID' where s.uid in (%s)"%IN(ch)):
        u=inv[s]
        if ti: keys[u]["R3_pqm_token"].add(H(ti))
        if ci: keys[u]["R3_pqm_csr"].add(H(ci))
        if cc: mapped[u]=cc
        stepinfo[u]={"step":s,"token_ind":H(ti) if ti else None,"csr_ind":H(ci) if ci else None,"mapped_consult":cc}
mc=sorted(set(mapped.values()))
rxm={}
for ch in chunks(mc):
    for cu,pid in q('select consult_uid,_parent_id from "individuals-prescriptions" where consult_uid in (%s) and _parent_id is not null'%IN(ch)): rxm.setdefault(cu,set()).add(H(pid))
for u,cu in mapped.items():
    if cu in rxm: keys[u]["R3_pqm_rx"]|=rxm[cu]
# ---- spans for overlap/duplicate checks
def ts(x):
    try: return dt.datetime.fromisoformat(str(x).replace("Z","+00:00")).replace(tzinfo=dt.timezone(dt.timedelta(hours=5,minutes=30))).timestamp() if "+" not in str(x)[10:] and "Z" not in str(x) else dt.datetime.fromisoformat(str(x).replace("Z","+00:00")).timestamp()
    except Exception: return None
def span(u):
    j=ix.get(u)
    if not j or not j.get("span_start") or not j.get("span_end"): return None
    a,b=ts(j["span_start"]),ts(j["span_end"])
    return (j.get("room_id"),a,b) if a and b and b>a else None
test_u={u for u,r in split0.items() if r["split"]=="test"}
def overlap_with(group):
    by=collections.defaultdict(list)
    for g in group:
        s=span(g)
        if s: by[(s[0],dt.datetime.fromtimestamp(s[1]).date())].append((s[1],s[2],g))
    return by
def ovl(u,by):
    s=span(u)
    if not s: return []
    out=[]
    for d_ in (dt.datetime.fromtimestamp(s[1]).date(),dt.datetime.fromtimestamp(s[1]).date()-dt.timedelta(days=1),dt.datetime.fromtimestamp(s[1]).date()+dt.timedelta(days=1)):
        for a,b,g in by.get((s[0],d_),[]):
            if g==u: continue
            o=min(b,s[2])-max(a,s[1]); sh=min(b-a,s[2]-s[1])
            if sh>0 and o/sh>=0.3: out.append(g)
    return out
BY_HELD=overlap_with(held_u); BY_TEST=overlap_with(test_u); BY_V02=overlap_with(U2)
# ---- classify
cls={}; cnt=collections.Counter(); out={}
for u in uids:
    allk=set().union(*keys[u].values()) if keys[u] else set()
    routes=sorted(keys[u]); why=None
    mc_=mapped.get(u)
    if u in held_u: cl="heldout"; why="uid_heldout"
    elif mc_ and mc_ in held_u: cl="heldout"; why="mapped_consult_heldout"
    elif allk&held_p: cl="heldout"; why="patient_heldout"
    elif ovl(u,BY_HELD): cl="heldout"; why="span_overlaps_heldout_consult"
    elif allk&test_p: cl="test"; why="patient_test_split"
    elif ovl(u,BY_TEST): cl="test"; why="span_overlaps_test_consult"
    elif not allk: cl="unknown"; why="no_key"
    elif u in U2 or (mc_ and mc_ in U2): cl="dup_v02"; why="already_in_v02_universe"
    elif ovl(u,BY_V02): cl="dup_v02"; why="span_overlaps_v02_consult"
    else: cl="clean"; why="ok"
    cnt[cl]+=1; cnt[cl+":"+why]+=1
    out[u]={"class":cl,"why":why,"keys":sorted(allk),"routes":routes,"mapped_consult":mc_,"rx_direct":u in rx_of,"rx_via_step":bool(mc_ and mc_ in rxm),
            "pool_set":R[u]["patient_keys"] and "clean" or "unknown","pqm":bool(ix.get(u,{}).get("pqm_step_uid")),"manifest":man.get(u,{}).get("status")}
# in-pool duplicates: two pool consults reaching the same underlying consult (mapped) or overlapping spans -> keep the one with Rx / plain key
cl_u=[u for u in uids if out[u]["class"]=="clean"]
BY_P=overlap_with(cl_u); drop=set()
for u in sorted(cl_u,key=lambda x:(not out[x]["rx_direct"],out[x]["pqm"],x)):
    if u in drop: continue
    for g in ovl(u,BY_P):
        if g not in drop and g!=u: drop.add(g)
seen_m={}
for u in sorted(cl_u,key=lambda x:(not out[x]["rx_direct"],out[x]["pqm"],x)):
    m=out[u]["mapped_consult"] or u
    if u in drop: continue
    if m in seen_m: drop.add(u)
    else: seen_m[m]=u
for u in drop: out[u]["class"]="dup_pool"; out[u]["why"]="duplicate_cut_of_another_pool_consult"; cnt["dup_pool"]+=1; cnt["clean"]-=1
# ---- hard asserts
cleanset=[u for u in uids if out[u]["class"]=="clean"]
assert not any(u in held_u for u in cleanset),"HELD-OUT UID IN CLEAN"
assert not any(set(out[u]["keys"])&held_p for u in cleanset),"HELD-OUT PATIENT IN CLEAN"
assert not any(set(out[u]["keys"])&test_p for u in cleanset),"TEST PATIENT IN CLEAN"
assert not any((out[u]["mapped_consult"] in held_u) for u in cleanset if out[u]["mapped_consult"]),"HELD-OUT MAPPED CONSULT IN CLEAN"
assert all(out[u]["keys"] for u in cleanset)
assert sum(1 for u in uids if out[u]["class"]=="clean")==len(cleanset)
rep=dict(cnt); rep["assert"]="ok"; rep["heldout_uids"]=len(held_u); rep["heldout_patients"]=len(held_p); rep["test_patients"]=len(test_p)
rep["clean_by_pool_set"]=dict(collections.Counter(out[u]["pool_set"] for u in cleanset))
rep["clean_manifest_ok"]=sum(1 for u in cleanset if out[u]["manifest"]=="ok")
rep["clean_with_rx"]=sum(1 for u in cleanset if out[u]["rx_direct"] or out[u]["rx_via_step"])
rep["clean_minutes"]=round(sum(float(R[u]["audio_min"]) for u in cleanset),1)
rep["route_counts_all"]=dict(collections.Counter(r for u in uids for r in out[u]["routes"]))
rep["unknown_still"]=[u for u in uids if out[u]["class"]=="unknown"][:10]
json.dump(out,open(W+"data/pool_keys.json","w"))
with open(W+"data/pool_classes.tsv","w") as f:
    f.write("consult_uid\tclass\twhy\troutes\tpqm\trx\tpatient_primary\n")
    for u in uids: f.write("%s\t%s\t%s\t%s\t%s\t%s\t%s\n"%(u,out[u]["class"],out[u]["why"],",".join(out[u]["routes"]),int(out[u]["pqm"]),int(out[u]["rx_direct"] or out[u]["rx_via_step"]),(out[u]["keys"] or [""])[0]))
json.dump(rep,open(W+"data/resolve_report.json","w"),indent=1); print(json.dumps(rep,indent=1))
