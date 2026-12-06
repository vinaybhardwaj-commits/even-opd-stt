import sys,os,json,collections
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
tot=collections.Counter()
for day in ["2026-10-06","2026-10-07","2026-10-08","2026-10-09","2026-10-10"]:
    c,r,tr=mb.query("""select t.metadata->>'INDIVIDUAL_UID', csr.individual_uid, p._parent_id from queue_token_steps s join queue_tokens t on t.uid=s.token_uid left join chart_service_request csr on csr.uid=s.metadata->>'SERVICE_REQUEST_UID' left join "individuals-prescriptions" p on p.consult_uid=csr.service_metadata__consult_uid where s.station='CONSULTATION' and (nullif(s.called_at,'')::timestamptz AT TIME ZONE 'Asia/Kolkata')::date='%s'::date"""%day)
    assert not tr
    for a,b,p in r:
        tot["steps"]+=1
        if p: tot["with_rx"]+=1; tot["tok==rx"]+= (a==p)
        if b: tot["with_csr_ind"]+=1; tot["tok==csr"]+= (a==b)
print(dict(tot))
