import os,sys,json,collections
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
from seglib import load_segments,group,apply_override
cons={r["consult_uid"]:r for r in tsv(LAB+"consults.tsv")}
index={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
OPS=json.load(open(W+"data/segs_override.json"))
utts=collections.defaultdict(list)
for l in open(W+"data/utts.jsonl"):
    u=json.loads(l); utts[u["uid"]].append(u)
tr=collections.defaultdict(float); dv=collections.defaultdict(float)
for f,d in (("train",tr),("dev",dv)):
    for l in open(W+"data/%s.jsonl"%f): u=json.loads(l); d[u["uid"]]+=u["dur"]/3600
spk=collections.Counter(); 
nogrp_h=0; nogrp=0; nogrp_langs=collections.Counter()
for uid,i in index.items():
    segs=load_segments(i["saaras"],retag=True)
    for s in segs: spk[s["lang"] if s["lang"] in LANGS else "other:"+str(s["lang"])]+=(s["t1"]-s["t0"])/3600
    gs=group(apply_override(segs,OPS.get(uid,[])))
    if not gs:
        nogrp+=1; nogrp_h+=float(cons[uid]["audio_min"])/60
        for s in segs: nogrp_langs[s["lang"]]+=(s["t1"]-s["t0"])/3600
print("index segment hours by tag",{k:round(v,1) for k,v in spk.most_common(8)})
print("zero-group consults",nogrp,"audio_h %.1f"%nogrp_h,"their saaras seg hours by tag",{k:round(v,1) for k,v in nogrp_langs.most_common(6)})
for sp in ("train","dev"):
    ids=[u for u,i in index.items() if i["split"]==sp]
    ah=sum(float(cons[u]["audio_min"])/60 for u in ids)
    with_utts=[u for u in ids if utts.get(u)]
    uh=sum(x["dur"] for u in ids for x in utts.get(u,[]))/3600
    kept=[u for u in ids if (tr if sp=="train" else dv).get(u)]
    print(sp,"index consults",len(ids),"audio_h %.1f"%ah,"| with utts",len(with_utts),"utt_h %.2f"%uh,"| kept consults",len(kept),"kept_h %.2f"%sum((tr if sp=="train" else dv)[u] for u in kept))
