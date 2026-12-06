import json,os,collections
last={}
for l in open("/home/eta/eta-data/consult/clips/index.jsonl"):
    try: d=json.loads(l)
    except: continue
    last[d["consult_uid"]]=d
hits=json.load(open("d2_hits.json"))
cut={u:d for u,d in last.items() if d.get("status")=="cut"}
print({k:cut[next(iter(hits))].get(k) for k in ("path","r2","minutes","bytes","ist_date","flags","rule","doctor_identified")})
dates=sorted(d["ist_date"] for d in cut.values()); print("cut dates",dates[0],dates[-1])
H=[cut[u] for u in hits]
mins=[d.get("minutes") or 0 for d in H]
print("hit consults",len(H),"hours",sum(mins)/60,"ge2min",sum(m>=2 for m in mins))
hd=sorted(d["ist_date"] for d in H);print(hd[0],hd[-1])
ex=sum(os.path.exists(os.path.join(d["path"],"consult.flac")) if d.get("path") else 0 for d in H);print("local flac exist",ex)
m=collections.Counter(d["ist_date"][:7] for d in H);print(m)
print(collections.Counter(bool(d.get("r2")) for d in H))
print(str(H[0].get("r2"))[:200])
# overlap with prod scribe 
import glob
ps=set()
for f in glob.glob("/home/eta/eta-data/prod-scribe-clips/*/*/*.transcript.json"):
    try: ps.add(json.load(open(f)).get("consult_uid"))
    except Exception as e: pass
print("prod scribe consult uids",len(ps),"overlap w cutter-all",len(ps&set(last)),"overlap hits",len(ps&set(hits)))
