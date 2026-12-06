import json,collections
B="/home/eta/eta-data/consult/clips/"
last={}
for l in open(B+"index.jsonl"):
    try: d=json.loads(l)
    except: continue
    last[d["consult_uid"]]=d
hits=json.load(open("d2_hits.json"))
m=sorted((last[u].get("minutes") or 0) for u in hits)
n=len(m)
for q in (0.05,0.25,0.5,0.75,0.9,0.95,0.99): print(q,m[int(q*n)])
print("sum h",sum(m)/60,"sum h capped45",sum(min(x,45) for x in m)/60, ">45:",sum(x>45 for x in m),">60:",sum(x>60 for x in m),"<2:",sum(x<2 for x in m))
print(collections.Counter(last[u].get("close_reason") for u in hits).most_common(5))
print("flags",collections.Counter(tuple(last[u].get("flags") or []) for u in hits).most_common(8))
