"""independent check: no held-out uid / patient, no test patient in data/index.jsonl, data/utts.jsonl (and train/dev.jsonl if present). usage: v3_heldout_check.py   (honours V3_W)"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
hp=heldout_patients(); hu=heldout_uids(); test_p={r["patient_key"] for r in tsv(LAB0+"split.tsv") if r["split"]=="test"}
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]; bad=0
for i in idx:
    if i["consult_uid"] in hu or set(i["all_patients"])&hp or set(i["all_patients"])&test_p or i["split"] not in ("train","dev"): bad+=1
uid={i["consult_uid"] for i in idx}; ut=[json.loads(l) for l in open(W+"data/utts.jsonl")]
assert all(u["uid"] in uid and u["uid"] not in hu for u in ut)
for sp in ("train","dev"):
    p=W+"data/%s.jsonl"%sp
    if os.path.exists(p): assert all(json.loads(l)["uid"] not in hu and json.loads(l)["uid"] in uid for l in open(p))
print("HELDOUT_CHECK consults %d utts %d held-out uids %d held-out patients %d test patients %d bad %d"%(len(idx),len(ut),len(hu),len(hp),len(test_p),bad)); assert bad==0; print("HELDOUT_CHECK_OK")
