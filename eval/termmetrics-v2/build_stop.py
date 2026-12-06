import sys,os,json,re,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from tm2 import *
held={r["consult_uid"] for r in tsv(NV2+"heldout600.tsv")}
idx=[json.loads(l) for l in open(SW+"data/index.jsonl")]
tr=[r for r in idx if r["split"]=="train" and r["consult_uid"] not in held]
df=collections.Counter()
for r in tr:
    seen=set()
    for s in saaras_segs(r["saaras"]):
        for w in (s.get("text") or "").split():
            x=re.sub(r"[^A-Za-z]","",w).lower()
            if len(x)>=3: seen.add(ph(x))
    df.update(seen)
json.dump({"n_consults":len(tr),"df":{k:v for k,v in df.items() if v>=10}},open("word_df.json","w"))
print(len(tr),sum(1 for v in df.values() if v>=25))
for w in ("paracetamol","thyroid","constipation","already","vitamin","binder","azitromisin","pantoprazol","domperidon"): print(w,df.get(ph(w),0))
