"""audio source resolver shared by index / long-split steps: plan (labelrun-v2 + labeler plan_new) -> v0.1 index -> linked_old -> clips index"""
import os,sys,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
_C={}
def _load():
    if _C: return
    plan={}
    for p in (LAB0+"plan.json",W+"labeler/plan_new.json"):
        if os.path.exists(p):
            for x in json.load(open(p)): plan.setdefault(x["consult_uid"],x)
    _C["plan"]=plan
    _C["old"]={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index_v2.jsonl")}
    _C["lo"]=json.load(open(LAB0+"linked_old.json"))["items"]
    cl={}
    for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
        r=json.loads(l); cl[r["consult_uid"]]=r
    _C["cl"]=cl
def audio_of(uid):
    _load(); plan,old,LO,cl=_C["plan"],_C["old"],_C["lo"],_C["cl"]
    if uid in plan and plan[uid].get("audio") and plan[uid]["audio"].get("kind")!="reuse": return plan[uid]["audio"],"plan"
    if uid in old and old[uid].get("audio"): return old[uid]["audio"],"old_index"
    if uid in LO: v=LO[uid]; return dict(kind="cutter",path=v["path"],r2_prefix=v["r2_prefix"],ist_date=v["ist_date"]),"linked_old"
    r=cl.get(uid)
    if r and r.get("status")=="cut" and r.get("ist_date") and r.get("room_slug"):
        p="%s/%s/%s"%(r["ist_date"],r["room_slug"],uid); return dict(kind="cutter",path=p,r2_prefix="consult-clips/"+p,ist_date=r["ist_date"]),"clips_index"
    return None,None
