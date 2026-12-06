import os,sys,json,csv
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-20261205/scripts"))
from common import *
LAB=os.path.expanduser("~/oc/fable/labelrun-v2-20261205/"); FILL=os.path.expanduser("~/oc/fable/saarasfill-20261205/")
hp=heldout_patients(); hu=heldout_uids()
pm=json.load(open(LAB+"patient_map.json")); sp={r["consult_uid"]:r for r in tsv(LAB+"split.tsv")}
fm={r["consult_uid"]:r for r in tsv(FILL+"manifest.tsv")}
lab={}
for l in open(LAB+"labels.jsonl"):
    r=json.loads(l); lab.setdefault(r["consult_uid"],r.get("patient_key"))
testp={r["patient_key"] for r in sp.values() if r["split"]=="test"}
def allkeys(u):
    ks={lab.get(u),pm.get(u),sp.get(u,{}).get("patient_key"),fm.get(u,{}).get("patient_key")}; return {k for k in ks if k}
for f in ("index.jsonl","utts.jsonl","train.jsonl","dev.jsonl","align_scores.jsonl"):
    U={json.loads(l).get("consult_uid") or json.loads(l).get("uid") for l in open(W+"data/"+f)}
    bad_u=[u for u in U if u in hu]; bad_p=[u for u in U if allkeys(u)&hp]; bad_t=[u for u in U if allkeys(u)&testp]; nok=[u for u in U if not allkeys(u)]; multi=[u for u in U if len(allkeys(u))>1]
    print(f,"consults",len(U),"heldout_uid",len(bad_u),"heldout_patient(any key source)",len(bad_p),"test_patient",len(bad_t),"no_key",len(nok),"conflicting_keys",len(multi))
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]
tr={i["patient_key"] for i in idx if i["split"]=="train"}; dv={i["patient_key"] for i in idx if i["split"]=="dev"}
print("train/dev patient overlap",len(tr&dv),"fill consults in index",sum(i.get("fill",False) for i in idx))
print("fill manifest cols",list(next(iter(fm.values())).keys())[:12])
# PHI: where do fill tx files live / perms
print("hints.json perms",oct(os.stat(W+"data/hints.json").st_mode)[-3:],"lexicon perms",oct(os.stat(W+"data/lexicon_v1.json").st_mode)[-3:])
