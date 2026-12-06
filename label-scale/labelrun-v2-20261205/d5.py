import json,sys,os,collections,glob
sys.path.insert(0,os.path.expanduser('~/dev/eta-lab/studies/2026-09-24-surgery-30'))
import mb
B="/home/eta/eta-data/consult/clips/"
last={}
for l in open(B+"index.jsonl"):
    try: d=json.loads(l)
    except: continue
    last[d["consult_uid"]]=d
hits=json.load(open("d2_hits.json"))
cut={u for u,d in last.items() if d.get("status")=="cut"}
print("status of latest rows:",collections.Counter(d["status"] for d in last.values()))
print("cut",len(cut),"linked",len(hits),"cut-unlinked",len(cut-set(hits)))
# unlinked cut: hours
ul=[last[u] for u in cut-set(hits)]
print("unlinked cut hours",sum(d.get("minutes") or 0 for d in ul)/60, "dates",collections.Counter(d["ist_date"][:7] for d in ul))
print("unlinked rule",collections.Counter(d.get("rule") for d in ul).most_common(6))
print("linked rule",collections.Counter(last[u].get("rule") for u in hits).most_common(6))
# presc-map
pm=json.load(open("/home/eta/eta-data/consult/clip-index/presc-map.json"))
extra=[u for u in pm if u in cut and u not in hits]
print("presc-map",len(pm),"in cut",sum(u in cut for u in pm),"in cut not in hits",len(extra))
rxu=set()
for u in extra:
    for e in pm[u]:
        if e.get("warehouse_prescription_uid"): rxu.add(e["warehouse_prescription_uid"])
print("extra rx uids",len(rxu))
if rxu:
    IN=",".join("'%s'"%x for x in rxu)
    c,r,tr=mb.query('select count(*),count(consult_uid),sum(case when is_draft then 0 else 1 end) from "individuals-prescriptions" where uid in (%s)'%IN)
    print(r)
# prod scribe
ps={}
for f in glob.glob("/home/eta/eta-data/prod-scribe-clips/*/*/*.transcript.json"):
    try: d=json.load(open(f)); ps[d.get("consult_uid")]=f.split("/")[-2]
    except: pass
print("prod scribe consults",len(ps),min(ps.values()),max(ps.values()))
IN=",".join("'%s'"%u for u in ps if u)
c,r,tr=mb.query('select count(distinct consult_uid) from "individuals-prescriptions" where consult_uid in (%s) and is_draft=false'%IN)
print("prod scribe w nondraft Rx",r)
