import json,os,collections
B="/home/eta/eta-data/consult/clips/"
last={}
for l in open(B+"index.jsonl"):
    try: d=json.loads(l)
    except: continue
    last[d["consult_uid"]]=d
hits=json.load(open("d2_hits.json"))
H=[last[u] for u in hits]
loc=[d for d in H if os.path.exists(B+d["path"]+"/consult.flac")]
print("hits",len(H),"local flac",len(loc))
c=collections.Counter(d["r2"]["status"] for d in H); print(c)
print("local bytes GB",sum(d["bytes"]["consult.flac"] for d in loc)/1e9, "all hits GB",sum(d["bytes"]["consult.flac"] for d in H)/1e9)
miss=[d for d in H if d not in loc]
print("missing dates",collections.Counter(d["ist_date"][:7] for d in miss))
print("mirrored in r2 of missing",collections.Counter(d["r2"]["status"] for d in miss))
