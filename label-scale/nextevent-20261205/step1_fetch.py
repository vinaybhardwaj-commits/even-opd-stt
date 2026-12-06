import json,collections,os
from nx import *
LO=json.load(open(LAB+"linked_old.json"))["items"]
idx={}
for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
    try:d=json.loads(l)
    except Exception: continue
    idx[d["consult_uid"]]=d
cands=[u for u,v in LO.items() if v["ist_date"]<="2026-11-04" and v["minutes"]>=2]
print("cands",len(cands))
rxu=[LO[u]["rx_uid"] for u in cands]
rx=qin("select uid,consult_uid,\"timestamp\"::text ts,doctor_uid,doctor_name_with_speciality dn,_parent_id patient,requires_medical_admission adm,medical_admission_note admnote,num_referrals,num_investigations,diagnosis_icd_codes icd,general_practitioner_prescription__plan_of_management::text pom, follow_up_type, next_follow_up_date nfd from \"individuals-prescriptions\" where uid in (%s)",rxu)
print("rx",len(rx))
R={r["uid"]:r for r in rx}
meds=qin("select _parent_id rx,brand_name,generic_name,strength,dosage,frequency,duration from \"individuals-prescriptions__medications\" where _parent_id in (%s)",rxu)
inv=qin("select _parent_id rx,investigation__name name,investigation__type typ,not_recommended nr from \"individuals-prescriptions__further_investigation\" where _parent_id in (%s)",rxu)
ref=qin("select _parent_id rx,specialist_type__name name,specialist_type__is_in_house inh,doctor_name,notes from \"individuals-prescriptions__refer_to\" where _parent_id in (%s)",rxu)
dg=qin("select _parent_id rx,diagnosis,icd_code from dpipe_prescription_pipeline__diagnosis where _parent_id in (%s)",rxu) if False else []
# dpipe tables are keyed by dpipe parent _id; map via presc_uid
dp=qin("select _id did,presc_uid,patient_need_hospitalization nh,individual_uid from dpipe_prescription_pipeline where presc_uid in (%s)",rxu)
did={d["did"]:d for d in dp}
dgs=qin("select _parent_id did,diagnosis,icd_code from dpipe_prescription_pipeline__diagnosis where _parent_id in (%s)",list(did)) if did else []
poms=qin("select _parent_id did,requires_surgery_or_procedure rs,surgery_or_procedure_recommendation rec,diagnosis__diagnosis_or_impression dx,diagnosis__icd_code icd from dpipe_prescription_pipeline__plan_of_management where _parent_id in (%s)",list(did)) if did else []
# also assessments diagnoses
asd=qin("select _parent_id rx,diagnosis__diagnosis_or_impression dx,diagnosis__icd_code icd,diagnosis__is_differential_diagnosis dd from \"individuals-prescriptions__assessments\" where _parent_id in (%s)",rxu)
pats=sorted({r["patient"] for r in rx if r["patient"]})
ind=qin("select uid,kx_uhid,dob,unverified_yob,gender,preferred_languages::text pl from individuals where uid in (%s)",pats)
json.dump(dict(rx=rx,meds=meds,inv=inv,ref=ref,dp=dp,dgs=dgs,poms=poms,asd=asd,ind=ind),open(H+"raw_t0.json","w"),default=str)
print("meds",len(meds),"inv",len(inv),"ref",len(ref),"dp",len(dp),"dgs",len(dgs),"poms",len(poms),"asd",len(asd),"ind",len(ind),"pats",len(pats))
