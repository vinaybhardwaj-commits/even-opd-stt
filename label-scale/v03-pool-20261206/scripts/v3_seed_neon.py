"""v0.2: seed data/neon_raw.jsonl with the v0.1 Neon results so ONLY windows that did not exist in v0.1 are sent to Neon (cost). v0.1 windows are matched to the rebuilt windows by (uid, t0, t1);
v0.1 audio mp3s are linked under the new wid. Prints how many v0.1 windows could not be matched (they are re-sent) and how many new windows need Neon.   Writes data/neon_seed_report.json"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import collections
V2=os.path.expanduser("~/oc/fable/sttft-v2-20261205/")
old={}
for l in open(W+"data/windows_v2.jsonl"): w=json.loads(l); old[(w["uid"],round(w["t0"],2),round(w["t1"],2))]=w["wid"]
raw={}
for l in open(W+"data/neon_raw_v2.jsonl"):
    o=json.loads(l)
    if o["ok"] or o["wid"] not in raw: raw[o["wid"]]=o
new=[json.loads(l) for l in open(W+"data/windows.jsonl")]; rows=[]; rep=collections.Counter(); matched_old=set()
os.makedirs(W+"data/win_audio",exist_ok=True)
for w in new:
    ow=old.get((w["uid"],round(w["t0"],2),round(w["t1"],2)))
    if ow:
        matched_old.add(ow); rep["matched_v01"]+=1
        o=raw.get(ow)
        if o and o["ok"]:
            r=dict(o); r["wid"]=w["wid"]; r["seeded_from"]=ow; rows.append(r); rep["seeded_ok"]+=1
        else: rep["matched_but_v01_failed"]+=1
        src=V2+"data/win_audio/%s.mp3"%ow; dst=W+"data/win_audio/%s.mp3"%w["wid"]
        if os.path.exists(src) and not os.path.exists(dst): os.symlink(src,dst)
    else: rep["new_window"]+=1
rep["v01_windows"]=len(old); rep["v01_windows_unmatched"]=len(old)-len(matched_old); rep["windows_total"]=len(new)
rep["new_windows_by_split"]=dict(collections.Counter(w["split"] for w in new if (w["uid"],round(w["t0"],2),round(w["t1"],2)) not in old))
rep["unmatched_v01_uids_sample"]=sorted({k[0] for k,v in old.items() if v not in matched_old})[:5]
with open(W+"data/neon_raw.jsonl","w") as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
json.dump(dict(rep),open(W+"data/neon_seed_report.json","w"),indent=1); log("neon seed: "+json.dumps(dict(rep)),W+"logs/neon_seed.log")
