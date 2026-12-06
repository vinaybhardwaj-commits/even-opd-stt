import os,sys,json,glob,collections,re
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
from seglib import load_segments,group
OUT=os.path.expanduser("~/oc/fable/v02-scope-20261205/")
held_p=heldout_patients(); held_u=heldout_uids()
pm=json.load(open(LAB+"patient_map.json"))
for r in json.load(open(NV2+"pool_v2.json")): pm.setdefault(r["consult_uid"],r["patient_key"])
for r in json.load(open(NV2+"heldout_full.json")): pm.setdefault(r["consult_uid"],r["patient_key"])
labels=set(json.loads(l)["consult_uid"] for l in open(LAB+"labels.jsonl"))
split={r["consult_uid"]:r for r in tsv(LAB+"split.tsv")}
test_p={r["patient_key"] for r in split.values() if r["split"]=="test"}
sidx=json.load(open(OUT+"sidx.json"))
index={json.loads(l)["consult_uid"] for l in open(W+"data/index.jsonl")}
# v3 index
s3={}
for p in glob.glob(os.path.expanduser("~/eta-data/reb/*/*/_consults/*/tracks/stt.sarvam-saaras-v3__*.json")):
    uid=p.split("/_consults/")[1].split("/")[0]
    try: t=json.load(open(p))
    except Exception: continue
    if t.get("status")!="ok": continue
    nw=sum(len((s.get("text") or "").split()) for s in t.get("segments",[]))
    if nw<1: continue
    s3[uid]=p
json.dump(s3,open(OUT+"s3idx.json","w"))
print("v4 consults",len(sidx),"v3 ok consults",len(s3),"v3 not in v4",len(set(s3)-set(sidx)))
# cutter clips latest row per consult
cl={}
for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
    r=json.loads(l); cl[r["consult_uid"]]=r
cut={u for u,r in cl.items() if r.get("status")=="cut"}
print("clips consults",len(cl),"cut",len(cut), "sample keys",[k for k in list(cl.values())[0].keys()][:40])
def lh(path):
    c=collections.Counter()
    try: gs=group(load_segments(path,retag=True))
    except Exception: return c
    for g in gs:
        d=g["t1"]-g["t0"]
        if d<=20.0: c[g["lang"]]+=d/3600
    return c
def pool(name,uids,src):
    n=0;tot=collections.Counter();unk_pat=0;lang_cons=collections.Counter()
    for u in uids:
        c=lh(src[u]); n+=1; tot.update(c)
        if u not in pm: unk_pat+=1
        if c: lang_cons[max(c,key=c.get)]+=1
    print("POOL",name,"consults",n,"unknown_patient",unk_pat,"hours<=20s groups",{k:round(v,1) for k,v in tot.items()},"total %.1f"%sum(tot.values()),"dominant-lang consults",dict(lang_cons))
    return tot
def excl(u): return u in held_u or pm.get(u) in held_p
# Q3: v4 consults outside labelled set
unl=[u for u in sidx if u not in labels]
print("v4 outside labels",len(unl),"of which heldout uid",sum(1 for u in unl if u in held_u),"heldout patient (via pm)",sum(1 for u in unl if pm.get(u) in held_p),"patient unknown",sum(1 for u in unl if u not in pm))
unl_ok=[u for u in unl if not excl(u)]
pool("v4_unlabelled_nonheldout",unl_ok,{u:sidx[u]["path"] for u in unl_ok})
unl_known=[u for u in unl_ok if u in pm]
pool("  of which patient known",unl_known,{u:sidx[u]["path"] for u in unl_known})
# test-split patients among them
print("unlabelled whose patient is in test split",sum(1 for u in unl_known if pm[u] in test_p))
# v3-only outside labels
v3only=[u for u in s3 if u not in sidx and u not in labels and not excl(u)]
pool("v3_only_unlabelled_nonheldout",v3only,s3)
v3only_l=[u for u in s3 if u not in sidx and u in labels and not excl(u)]
pool("v3_only_labelled_nonheldout",v3only_l,s3)
# cut clips with no saaras (v3 or v4)
nosa=[u for u in cut if u not in sidx and u not in s3 and not excl(u)]
print("cut clips with no v3/v4 saaras, non-heldout:",len(nosa),"of which labelled",sum(1 for u in nosa if u in labels))
