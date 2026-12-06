import json,sys,os,collections
sys.path.insert(0,os.path.expanduser('~/dev/eta-lab/studies/2026-09-24-surgery-30'))
import mb
last={}
for l in open("/home/eta/eta-data/consult/clips/index.jsonl"):
    try: d=json.loads(l)
    except: continue
    last[d["consult_uid"]]=d
cut={u:d for u,d in last.items() if d.get("status")=="cut"}
print("latest rows",len(last),"cut",len(cut))
uids=sorted(cut)
hits={}
for i in range(0,len(uids),500):
    ch=uids[i:i+500]
    IN=",".join("'%s'"%u for u in ch)
    c,r,tr=mb.query('select consult_uid,uid,is_draft,type_of_prescription from "individuals-prescriptions" where consult_uid in (%s)'%IN)
    for x in r: hits.setdefault(x[0],[]).append(x[1:])
print("cut consults with any Rx",len(hits))
ndr=sum(1 for u,v in hits.items() if any(not (t[1] in (True,'true')) for t in v))
print("with non-draft Rx",ndr)
json.dump(hits,open("d2_hits.json","w"))
c,r,tr=mb.query('select count(*),count(consult_uid),min("timestamp"),max("timestamp") from "individuals-prescriptions"')
print(c,r)
