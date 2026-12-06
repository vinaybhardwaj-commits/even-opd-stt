"""v0.2 step U: build the training universe and prove, per consult, that no patient of it is held-out.
Patient evidence (read-only Metabase DB13, individuals-prescriptions._parent_id, the same sha256[:12] key as labelrun-v2/patient_map): EVERY patient of a consult is checked (a cap_90m span can hold several).
A consult is admissible only if it has >=1 resolved patient and none of them is held-out or in the test split, and its uid is not held-out.
Categories: old (already in the v0.1 index), A (labelled but labels incomplete, v4/fill text exists), B (unlabelled v4, patient known from pm maps), C (unlabelled v4, patient resolved through Metabase now), X_* = excluded with a reason.
Writes data/universe.json, data/pm_all.json, data/universe_report.json.  usage: v3_universe.py [--no-db]"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import load_segments,group
import collections,hashlib
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
LOG=W+"logs/v3_universe.log"
held_p=heldout_patients(); held_u=heldout_uids()
pm=json.load(open(LAB0+"patient_map.json"))
for r in json.load(open(NV2+"pool_v2.json")): pm.setdefault(r["consult_uid"],r["patient_key"])
for r in json.load(open(NV2+"heldout_full.json")): pm.setdefault(r["consult_uid"],r["patient_key"])
split0={r["consult_uid"]:r for r in tsv(LAB0+"split.tsv")}
test_p={r["patient_key"] for r in split0.values() if r["split"]=="test"}
pk_split={}
for r in split0.values(): pk_split.setdefault(r["patient_key"],r["split"])
labels=collections.defaultdict(list)
for l in open(LAB0+"labels.jsonl"):
    r=json.loads(l); labels[r["consult_uid"]].append(r)
plan0={x["consult_uid"]:x for x in json.load(open(LAB0+"plan.json"))}
LO=json.load(open(LAB0+"linked_old.json"))["items"]
# ---- Saaras v4 index (fresh) + fill manifest
SIX=W+"data/saaras_index.json"
if os.path.exists(SIX) and time.time()-os.path.getmtime(SIX)<6*3600: sidx=json.load(open(SIX))
else:
    sidx={}
    for p in glob.glob(os.path.expanduser("~/eta-data/reb/*/*/_consults/*/tracks/stt.sarvam-saaras-v4__*.json")):
        uid=p.split("/_consults/")[1].split("/")[0]
        try: t=json.load(open(p)); ex=t.get("extras",{})
        except Exception: continue
        if t.get("status")!="ok": continue
        nw=sum(len((s.get("text") or "").split()) for s in t.get("segments",[]))
        if nw<1: continue
        mode=ex.get("mode") or t.get("config",{}).get("job_parameters",{}).get("mode") or "?"
        k=(1 if mode=="transcribe" else 0, ex.get("created_at",""))
        cur=sidx.get(uid)
        if cur is None or tuple(cur["k"])<k: sidx[uid]={"path":p,"mode":mode,"k":list(k),"n_words":nw}
    json.dump(sidx,open(SIX,"w"))
FILL=os.path.expanduser("~/oc/fable/saarasfill-20261205/")
fm={}
for r in tsv(FILL+"manifest.tsv"): fm[r["consult_uid"]]=r
def fill_path(uid):
    r=fm.get(uid)
    if not r or r["status"]!="ok": return None
    fp=FILL+"tx/%s.json"%uid
    try: t=json.load(open(fp)); nw=sum(len((x.get("text") or "").split()) for x in t.get("segments",[]))
    except Exception: return None
    return fp if nw>=1 else None
old_index={}
if os.path.exists(W+"data/index_v2.jsonl"):
    old_index={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index_v2.jsonl")}
else: raise SystemExit("data/index_v2.jsonl (copy of the v0.1 index) missing")
# ---- candidates
cand=collections.OrderedDict()
def add(uid,cat,path,mode,fill):
    if uid not in cand: cand[uid]={"consult_uid":uid,"cat":cat,"saaras":path,"saaras_mode":mode,"fill":fill}
for uid,i in old_index.items(): add(uid,"old",i["saaras"],i["saaras_mode"],bool(i.get("fill")))
rep=collections.Counter()
for uid,rs in labels.items():
    if uid in cand: continue
    p=sidx[uid]["path"] if uid in sidx else fill_path(uid)
    if not p: rep["labelled_not_in_index_no_text"]+=1; continue
    add(uid,"A" if not all(r.get("complete") for r in rs) else "A_complete",p,sidx[uid]["mode"] if uid in sidx else "transcribe",uid not in sidx)
for uid in sidx:
    if uid in cand or uid in labels: continue
    add(uid,"B" if uid in pm else "C",sidx[uid]["path"],sidx[uid]["mode"],False)
log("candidates by cat: %s"%dict(collections.Counter(c["cat"] for c in cand.values())),LOG)
# ---- patient evidence (all patients per consult)
PMA=W+"data/pm_all.json"; pma=json.load(open(PMA)) if os.path.exists(PMA) else {}
need=[u for u in cand if u not in pma]
if need and "--no-db" not in sys.argv:
    import mb
    for i in range(0,len(need),300):
        ch=need[i:i+300]; IN=",".join("'%s'"%x for x in ch)
        c,r,tr=mb.query('select consult_uid,_parent_id from "individuals-prescriptions" where consult_uid in (%s) and _parent_id is not null'%IN)
        assert not tr,"metabase truncated"
        got=collections.defaultdict(set)
        for cu,p in r: got[cu].add(hashlib.sha256(p.encode()).hexdigest()[:12])
        for u in ch: pma[u]=sorted(got.get(u,()))
        log("metabase patients %d/%d"%(min(i+300,len(need)),len(need)),LOG)
    json.dump(pma,open(PMA,"w"))
def pks(u):
    s=set(pma.get(u,()))
    if u in pm: s.add(pm[u])
    return s
out={}
dev_h=lambda pk: int(hashlib.sha256((pk+"|v02split").encode()).hexdigest(),16)%100
for uid,c in cand.items():
    ps=pks(uid); cat=c["cat"]
    if uid in held_u: rep["X_heldout_uid"]+=1; continue
    if not ps: rep["X_%s_no_patient_evidence"%cat]+=1; continue
    if ps&held_p: rep["X_heldout_patient"]+=1; continue
    if ps&test_p: rep["X_test_patient"]+=1; continue
    pk=sorted(ps)[0]
    sp=split0.get(uid,{}).get("split") or next((pk_split[p] for p in sorted(ps) if p in pk_split),None) or ("dev" if dev_h(pk)<10 else "train")
    if sp not in ("train","dev"): rep["X_split_%s"%sp]+=1; continue
    c=dict(c,patient_key=pk,all_patients=sorted(ps),split=sp,labelled=uid in labels,rx_linked=uid in LO)
    out[uid]=c; rep["in_"+cat]+=1; rep["in_"+cat+"_"+sp]+=1
# resolved-by-metabase C that were not in pm
rep["C_resolved_total"]=sum(1 for u,c in out.items() if c["cat"]=="C")
json.dump(out,open(W+"data/universe.json","w"))
# held-out assert over the whole admitted set (all patients + uids)
assert not any(set(c["all_patients"])&held_p for c in out.values()),"HELD-OUT PATIENT IN UNIVERSE"
assert not any(u in held_u for u in out),"HELD-OUT CONSULT IN UNIVERSE"
assert not any(set(c["all_patients"])&test_p for c in out.values()),"test patient in universe"
# hours by language (<=20 s groups AND >20 s groups: the split step below makes the long ones usable)
H=collections.defaultdict(collections.Counter)
for uid,c in out.items():
    try:
        for g in group(load_segments(c["saaras"],retag=True),maxlen=20.0):
            H[c["cat"]][g["lang"]]+=(g["t1"]-g["t0"])/3600
    except Exception as e: rep["seg_load_fail"]+=1
rep["hours_by_cat_lang"]={k:{l:round(v,1) for l,v in c.items()} for k,c in H.items()}
rep["admitted"]=len(out); json.dump(dict(rep),open(W+"data/universe_report.json","w"),indent=1)
log("universe: "+json.dumps(dict(rep)),LOG)
