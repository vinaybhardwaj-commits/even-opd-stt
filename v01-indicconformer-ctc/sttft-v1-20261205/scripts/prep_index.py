"""Step 0: build the training universe. Joins labels, consults, split, patient_map, Saaras tracks. Enforces the held-out exclusion with asserts.
Writes data/index.jsonl and data/index_report.json. Usage: python3 -B prep_index.py [--allow-partial]"""
import sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))) if False else None
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import collections
LOG=W+"logs/prep_index.log"
held_p=heldout_patients(); held_u=heldout_uids()
log("heldout patients %d consults %d"%(len(held_p),len(held_u)),LOG)
pm=json.load(open(LAB+"patient_map.json"))
plan={x["consult_uid"]:x for x in json.load(open(LAB+"plan.json"))}
split={r["consult_uid"]:r for r in tsv(LAB+"split.tsv")}
rows=[json.loads(l) for l in open(LAB+"labels.jsonl")]
bycon=collections.defaultdict(list)
for r in rows: bycon[r["consult_uid"]].append(r)
# Saaras index (cached)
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
log("saaras index: %d consults with a successful v4 track"%len(sidx),LOG)
FILL=os.path.expanduser("~/oc/fable/saarasfill-20261205/")
fm={}
for r in tsv(FILL+"manifest.tsv"): fm[r["consult_uid"]]=r          # append-only: the LAST row per consult_uid wins
def fill_ok(uid):
    r=fm.get(uid)
    if not r or r["status"]!="ok": return None
    fp=FILL+"tx/%s.json"%uid
    try: t=json.load(open(fp)); nw=sum(len((x.get("text") or "").split()) for x in t.get("segments",[]))
    except Exception: return None
    return fp if nw>=1 else None
nfill=0
for uid,r in fm.items():
    if r["set"]=="train" and uid not in sidx:
        fp=fill_ok(uid)
        if fp: sidx[uid]={"path":fp,"mode":"transcribe","k":[1,""],"n_words":1,"fill":True}; nfill+=1
log("saarasfill train consults with ok non-empty text and no existing v4 track: %d"%nfill,LOG)
rep=collections.Counter(); out=[]
test_p={r["patient_key"] for r in split.values() if r["split"]=="test"}
for uid,rs in bycon.items():
    pk=rs[0]["patient_key"] or pm.get(uid)
    assert pk, ("consult without patient_key: cannot prove it is not held-out",uid)      # F6: never let an unknown patient pass the held-out filter
    rep["consults_in_labels"]+=1
    if uid in held_u or pk in held_p: rep["removed_heldout"]+=1; continue
    if pk in test_p: rep["removed_split_test"]+=1; continue
    if not all(r.get("complete") for r in rs): rep["removed_incomplete"]+=1; continue
    if any(r["canary_hit"] for r in rs): rep["removed_canary_hit"]+=1; continue
    if uid not in sidx: rep["removed_no_saaras"]+=1; continue
    sp=split.get(uid,{}).get("split")
    if sp is None: rep["removed_no_split_row"]+=1; continue
    pl=plan.get(uid)
    out.append({"consult_uid":uid,"patient_key":pk,"split":sp,"source":rs[0]["source"],"saaras":sidx[uid]["path"],"saaras_mode":sidx[uid]["mode"],"audio":(pl or {}).get("audio"),"n_labels":len(rs),"fill":bool(sidx[uid].get("fill"))})
    rep["kept_"+sp]+=1; rep["kept_via_fill"]+=int(bool(sidx[uid].get("fill")))
# saarasfill consults not accepted above: (a) never labelled, or (b) labels still INCOMPLETE (label job not finished): usable as plain Saaras text, labels add corrections later.
# Never taken: held-out / test patients, canary hits, consults whose complete labels already got them removed above.
have={o["consult_uid"] for o in out}
for uid,r in fm.items():
    if r["set"]!="train": continue
    rep["fill_manifest_train_rows"]+=1
    if r["status"]!="ok": rep["fill_skip_status_"+r["status"]]+=1; continue
    fp=fill_ok(uid)
    if not fp: rep["fill_skip_empty_text"]+=1; continue
    pk=pm.get(uid) or split.get(uid,{}).get("patient_key")
    assert pk, ("fill consult without patient_key",uid)                                    # F6
    if uid in held_u or pk in held_p: rep["fill_removed_heldout"]+=1; continue
    if pk in test_p: rep["fill_removed_split_test"]+=1; continue
    if uid in have: continue
    rs=bycon.get(uid,[])
    if any(x["canary_hit"] for x in rs): rep["fill_removed_canary_hit"]+=1; continue
    if rs and all(x.get("complete") for x in rs): rep["fill_skip_complete_labels_removed_above"]+=1; continue
    sp=split.get(uid,{}).get("split")
    if sp not in ("train","dev"): rep["fill_removed_not_train_dev"]+=1; continue
    pl=plan.get(uid)
    if not pl: rep["fill_removed_no_plan"]+=1; continue
    out.append({"consult_uid":uid,"patient_key":pk,"split":sp,"source":pl.get("source"),"saaras":fp,"saaras_mode":"transcribe","audio":pl.get("audio"),"n_labels":len(rs),"fill":True,"labels_incomplete":bool(rs)})
    rep["fill_kept_"+sp+("_labels_incomplete" if rs else "_unlabelled")]+=1
# hard asserts
assert not any(o["patient_key"] in held_p for o in out), "HELD-OUT PATIENT IN TRAINING INDEX"
assert not any(o["consult_uid"] in held_u for o in out), "HELD-OUT CONSULT IN TRAINING INDEX"
assert not any(o["patient_key"] in test_p for o in out if o["split"]!="test"), "test patient leaked to train/dev"
assert all(o["split"] in ("train","dev") for o in out)
with open(W+"data/index.jsonl","w") as f:
    for o in out: f.write(json.dumps(o)+"\n")
json.dump(dict(rep),open(W+"data/index_report.json","w"),indent=1)
log("index: "+json.dumps(dict(rep)),LOG)
