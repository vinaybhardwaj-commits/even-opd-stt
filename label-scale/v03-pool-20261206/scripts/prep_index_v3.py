"""v0.2 step 0: the training index = data/universe.json (admitted consults: held-out/test patients and uids already excluded, all patients checked) joined with labels_v3 and the audio source.
Drops: canary-hit consults (labelled), consults with no usable audio source, consults without a split. Keeps labelled-but-still-incomplete consults as Saaras-only text (labels_incomplete=True).
Hard asserts at the end: no held-out uid/patient, no test patient in train/dev. Writes data/index.jsonl and data/index_report.json.   usage: prep_index_v3.py [--smoke N]"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import collections
LOG=W+"logs/prep_index.log"
held_p=heldout_patients(); held_u=heldout_uids()
U=json.load(open(W+"data/universe.json"))
plan={x["consult_uid"]:x for x in json.load(open(LAB+"plan.json"))}
labels=collections.defaultdict(list)
for l in open(LAB+"labels.jsonl"):
    r=json.loads(l); labels[r["consult_uid"]].append(r)
LO=json.load(open(LAB0+"linked_old.json"))["items"]
cl={}
for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
    r=json.loads(l); cl[r["consult_uid"]]=r
split0={r["consult_uid"]:r for r in tsv(LAB0+"split.tsv")}
old_index={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index_v2.jsonl")}
from v3_audio import audio_of
rep=collections.Counter(); out=[]
uids=sorted(U)
if "--smoke" in sys.argv:
    n=int(sys.argv[sys.argv.index("--smoke")+1]); import random; rr=random.Random(7)
    by=collections.defaultdict(list)
    for u in uids: by[U[u]["cat"]].append(u)
    uids=[]; 
    for cat,k in (("old",n*2//5),("A",n*2//5),("C",n//5)): uids+=rr.sample(by[cat],min(k,len(by[cat])))
    rep["smoke"]=len(uids)
for uid in uids:
    c=U[uid]; rs=labels.get(uid,[])
    if uid in held_u or set(c["all_patients"])&held_p: rep["removed_heldout"]+=1; continue
    if any(r.get("canary_hit") for r in rs): rep["removed_canary_hit"]+=1; continue
    a,src=audio_of(uid)
    if not a: rep["removed_no_audio_source"]+=1; continue
    rep["audio_from_"+src]+=1
    out.append({"consult_uid":uid,"patient_key":c["patient_key"],"all_patients":c["all_patients"],"split":c["split"],"source":(plan.get(uid) or {}).get("source") or "old_eta","saaras":c["saaras"],"saaras_mode":c["saaras_mode"],"audio":a,
                "n_labels":len(rs),"fill":bool(c.get("fill")),"cat":c["cat"],"labels_complete":bool(rs) and all(r.get("complete") for r in rs),"labels_incomplete":bool(rs) and not all(r.get("complete") for r in rs)})
    rep["kept_%s_%s"%(c["cat"],c["split"])]+=1
test_p={r["patient_key"] for r in split0.values() if r["split"]=="test"}
assert not any(o["patient_key"] in held_p or set(o["all_patients"])&held_p for o in out),"HELD-OUT PATIENT IN TRAINING INDEX"
assert not any(o["consult_uid"] in held_u for o in out),"HELD-OUT CONSULT IN TRAINING INDEX"
assert not any(set(o["all_patients"])&test_p for o in out),"test patient leaked to train/dev"
assert all(o["split"] in ("train","dev") for o in out)
with open(W+"data/index.jsonl","w") as f:
    for o in out: f.write(json.dumps(o)+"\n")
rep["index_total"]=len(out); json.dump(dict(rep),open(W+"data/index_report.json","w"),indent=1)
log("index: "+json.dumps(dict(rep)),LOG)
