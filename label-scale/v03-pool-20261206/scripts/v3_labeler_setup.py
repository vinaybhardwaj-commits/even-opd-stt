"""v0.2: build labeler/ = a private copy of the heldout-labels-20261205 labelling pipeline (the one with the wait() double-spend fix), pointed at this run.
Never touches heldout-labels-20261205 or labelrun-v2 (read-only inputs). Set 'va' = category A consults (labelrun-v2 audio windows already in GCS, only missing windows are requested),
set 'vn' = categories B/C (plan_new.json, windows prepped by labeler/prep_new.py). Hard spend cap INR 15000 in labeler/common.py.
usage: v3_labeler_setup.py"""
import os,sys,json,glob,re,shutil,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
L=W+"labeler/"; os.makedirs(L,exist_ok=True)
def sub_copy(src,dst,subs):
    s=open(src).read()
    for a,b in subs:
        assert a in s,(src,a); s=s.replace(a,b)
    open(dst,"w").write(s)
H=HO_LAB
sub_copy(H+"common.py",L+"common.py",[("OUT=os.path.expanduser('~/oc/fable/heldout-labels-20261205')","OUT=os.path.expanduser('~/oc/fable/sttft-v3-20261205/labeler')"),
    ("CAP_INR=60000.0; SAFETY_INR=3000.0","CAP_INR=15000.0; SAFETY_INR=400.0      # v0.2 hard cap for ALL labelling of the newly added consults (D4 gate)"),("sys.path.insert(0,OUT+'/pylib')","sys.path.insert(0,HO+'/pylib')")])
s=open(L+"common.py").read(); s=s.replace("import os,sys,json,re,time,subprocess,urllib.request,urllib.error\n","import os,sys,json,re,time,subprocess,urllib.request,urllib.error\nHO=os.path.expanduser('~/oc/fable/heldout-labels-20261205')\n",1); open(L+"common.py","w").write(s)
sub_copy(H+"pipeline.py",L+"pipeline.py",[("sys.path.insert(0,os.path.expanduser('~/oc/fable/heldout-labels-20261205'))","sys.path.insert(0,os.path.expanduser('~/oc/fable/sttft-v3-20261205/labeler'))"),
    ("{BUCKET}/heldout/","{BUCKET}/v02/"),("eta-heldout-","eta-v02-")])
assert "heldout/" not in open(L+"pipeline.py").read().replace("heldout-labels","")
sub_copy(H+"runset.py",L+"runset.py",[("OUT=os.path.expanduser('~/oc/fable/heldout-labels-20261205')","OUT=os.path.expanduser('~/oc/fable/sttft-v3-20261205/labeler')")])
shutil.copy(H+"prompt.txt",L+"prompt.txt"); shutil.copy(H+"prep_new.py",L+"prep_new.py")
sub_copy(L+"prep_new.py",L+"prep_new.py",[("sys.path.insert(0,os.path.expanduser('~/oc/fable/heldout-labels-20261205'))","sys.path.insert(0,os.path.expanduser('~/oc/fable/sttft-v3-20261205/labeler'))"),("f'{BUCKET}/audio_h/","f'{BUCKET}/audio_v02/"),("plan=json.load(open(OUT+'/plan.json'))","plan=json.load(open(OUT+'/plan_new.json'))"),("fn=f'{OUT}/items_new_w{W}.jsonl'","fn=f'{OUT}/items_new_w{W}.jsonl'")])
assert "audio_h" not in open(L+"prep_new.py").read()
for f in ("pylib",): 
    if not os.path.exists(L+f): os.symlink(H+f,L+f)
for f in ("stem_map.json","decoy_sources.json"): shutil.copy(LAB0+f,L+f)
# patient map for pipeline.label: old map + resolved first patient per consult (the final consult->patient truth lives in data/universe.json)
U=json.load(open(W+"data/universe.json")); pm=json.load(open(LAB0+"patient_map.json"))
for u,c in U.items(): pm.setdefault(u,c["patient_key"])
json.dump(pm,open(L+"patient_map.json","w"))
# plan.json for pipeline.label (PLAN[cu]['audio'] only used for transcript lookup) = old plan + new plan
plan=json.load(open(LAB0+"plan.json")); pn=json.load(open(L+"plan_new.json")) if os.path.exists(L+"plan_new.json") else []
json.dump(plan+pn,open(L+"plan.json","w"))
# set va: category-A items + their existing window records
A={u for u,c in U.items() if c["cat"]=="A"}
items=[]; 
for f in sorted(glob.glob(LAB0+"items_o*.json")):
    for it in json.load(open(f))["items"]:
        if it["consult_uid"] in A: items.append(it)
assert len({i["consult_uid"] for i in items})==len(A),("A consults without items",len(A)-len({i["consult_uid"] for i in items}))
json.dump({"set":"va","items":items},open(L+"items_va.json","w"))
ids={i["id"] for i in items}; n=collections.Counter()
for st in "hnc":
    if os.path.exists(L+"win_va_%s.jsonl"%st): n[st]=sum(1 for _ in open(L+"win_va_%s.jsonl"%st)); continue      # never clobber collected window results on a re-run
    with open(L+"win_va_%s.jsonl"%st,"w") as out:
        for f in sorted(glob.glob(LAB0+"win_o*_%s.jsonl"%st)):
            for l in open(f):
                o=json.loads(l)
                if o["item"] in ids: out.write(l if l.endswith("\n") else l+"\n"); n[st]+=1
open(L+"jobs.json","a").close()
if os.path.getsize(L+"jobs.json")==0: open(L+"jobs.json","w").write("{}")
print("labeler ready: items_va",len(items),"consults",len({i['consult_uid'] for i in items}),"existing win records",dict(n),"plan_new",len(pn))
