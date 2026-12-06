import sys,os,csv,json,hashlib,collections
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
H=lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]
P=os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/")
rows=list(csv.DictReader(open(P+"targets_clean.tsv"),delimiter="\t"))+list(csv.DictReader(open(P+"targets_unknown.tsv"),delimiter="\t"))
uids=[r["consult_uid"] for r in rows]; kn={r["consult_uid"]:r["patient_keys"] for r in rows}
T={}
for i in range(0,len(uids),300):
    IN=",".join("\x27%s\x27"%u for u in uids[i:i+300])
    c,r,tr=mb.query("select consult_uid,doctor_uid,start_at,end_at,is_pulse_consult,room_id from scribe_consult_transcripts where consult_uid in (%s)"%IN)
    for x in r: T[x[0]]=dict(zip(c,x))
    c,r,tr=mb.query("select consult_uid,individual_uid from scribe_consult_recordings where consult_uid in (%s)"%IN)
    for x in r: T.setdefault(x[0],{})["rec_ind"]=H(x[1]) if x[1] else None
json.dump(T,open("data/probe_tx.json","w"))
cn=collections.Counter()
for u in uids:
    k="clean" if kn[u] else "unk"; t=T.get(u)
    cn[k+"_total"]+=1
    if t and t.get("doctor_uid"): cn[k+"_has_tx"]+=1
    if t and t.get("is_pulse_consult")=="True": cn[k+"_pulse"]+=1
    if t and t.get("rec_ind"): cn[k+"_rec_ind"]+=1
    if t and t.get("rec_ind") and kn[u]: cn["clean_rec_match"]+= t["rec_ind"] in kn[u].split(",")
print(dict(cn))
