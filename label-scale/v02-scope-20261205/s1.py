import os,sys,json,glob,collections,csv
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
from seglib import load_segments,group
OUT=os.path.expanduser("~/oc/fable/v02-scope-20261205/")
held_p=heldout_patients(); held_u=heldout_uids()
pm=json.load(open(LAB+"patient_map.json"))
plan={x["consult_uid"]:x for x in json.load(open(LAB+"plan.json"))}
split={r["consult_uid"]:r for r in tsv(LAB+"split.tsv")}
cons={r["consult_uid"]:r for r in tsv(LAB+"consults.tsv")}
labels=collections.defaultdict(list)
for l in open(LAB+"labels.jsonl"):
    r=json.loads(l); labels[r["consult_uid"]].append(r)
print("labels consults",len(labels),"plan",len(plan),"split",len(split),"consults.tsv",len(cons),"heldout uids",len(held_u),"heldout pats",len(held_p))
# fresh saaras index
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
print("fresh saaras v4 consults",len(sidx))
json.dump(sidx,open(OUT+"sidx.json","w"))
