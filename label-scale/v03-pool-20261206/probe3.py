import sys,os,csv,json,hashlib,collections,datetime
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
H=lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]
P=os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/")
rows=list(csv.DictReader(open(P+"targets_clean.tsv"),delimiter="\t"))
T=json.load(open("data/probe_tx.json"))
c,r,tr=mb.query("select column_name from information_schema.columns where table_schema=\x27public\x27 and table_name=\x27individuals-prescriptions\x27 and (column_name ilike \x27%time%\x27 or column_name ilike \x27%_at\x27 or column_name ilike \x27%date%\x27) order by 1")
print([x[0] for x in r])
r0=[x for x in rows if x["consult_uid"] in T and T[x["consult_uid"]].get("doctor_uid")][:5]
for x in r0:
    t=T[x["consult_uid"]]; print(t["doctor_uid"],t["start_at"],t["end_at"])
    c,rr,tr=mb.query("select _parent_id,consult_uid,_create_time,_update_time from \"individuals-prescriptions\" where doctor_uid=\x27%s\x27 and _create_time>=\x27%s\x27::timestamptz-interval \x272 hours\x27 and _create_time<=\x27%s\x27::timestamptz+interval \x272 hours\x27 order by _create_time"%(t["doctor_uid"],t["start_at"],t["end_at"]))
    print(x["patient_keys"],[(H(a),b==x["consult_uid"],str(c_)[:19]) for a,b,c_,d in rr][:12])
