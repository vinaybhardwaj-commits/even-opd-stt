import json,time
from nx import *
sel=json.load(open(H+"heldout_full.json"))
pu=sorted({c["patient_uid"] for c in sel}); uh=sorted({c["uhid"] for c in sel})
out={}
def T(n,v): print(n,len(v),flush=True); out[n]=v
T("rx",qin("select uid,consult_uid,\"timestamp\"::text ts,doctor_uid,doctor_name_with_speciality dn,_parent_id patient,is_draft,diagnosis_icd_codes icd,requires_medical_admission adm,general_practitioner_prescription__plan_of_management::text pom,follow_up_type,next_follow_up_date nfd from \"individuals-prescriptions\" where _parent_id in (%s)",pu))
rxu=[r["uid"] for r in out["rx"]]
T("meds",qin("select _parent_id rx,brand_name,generic_name,strength,dosage,frequency,duration from \"individuals-prescriptions__medications\" where _parent_id in (%s)",rxu))
T("inv",qin("select _parent_id rx,investigation__name name,not_recommended nr from \"individuals-prescriptions__further_investigation\" where _parent_id in (%s)",rxu))
T("ref",qin("select _parent_id rx,specialist_type__name name from \"individuals-prescriptions__refer_to\" where _parent_id in (%s)",rxu))
dp=qin("select _id did,presc_uid from dpipe_prescription_pipeline where presc_uid in (%s)",rxu); T("dp",dp)
did=[d["did"] for d in dp]
T("dgs",qin("select _parent_id did,diagnosis,icd_code from dpipe_prescription_pipeline__diagnosis where _parent_id in (%s)",did))
T("poms",qin("select _parent_id did,requires_surgery_or_procedure rs,surgery_or_procedure_recommendation rec,diagnosis__diagnosis_or_impression dx,diagnosis__icd_code icd from dpipe_prescription_pipeline__plan_of_management where _parent_id in (%s)",did))
T("sc",qin("select uid,individual_uid,prescription_uid,status,procedure_name,created_at::text ca,planned_surgery_date::text psd,ot__start_at::text ots,ot__status,admission__admitted_at::text adm_at from surgery_cases where individual_uid in (%s)",pu))
T("bill",qin("select uhid,service_type,service_item_name item,order_date_time::text odt,patient_type pt,status,visit_id_admission_id vid,admission_date_time::text adt,quantity qty from kx_billing_records where uhid in (%s) and service_type in ($$Pharmacy$$,$$Pathology$$,$$Radiology$$,$$Cardiology$$,$$Procedure$$,$$Surgery$$,$$IP Package$$,$$OP Package$$,$$Physiotherapy$$,$$OP Consultation$$)",uh))
T("adm",qin("select uhid,admission_date_time::text adt,status,admission_type,treating_department_name dept,admitting_doctor_speciality sp from kx_ip_admissions where uhid in (%s)",uh))
T("appt",qin("select uhid,appointment_date_time::text adt,status,department,sub_department_name sd,doctor_name,speciality,visit_type,consultation_type from kx_appointment_records where uhid in (%s)",uh))
T("ot",qin("select uhid,surgery_name,created_at::text ca,status from kx_clinical_template_ot_notes where uhid in (%s)",uh))
T("kxrx",qin("select uhid,appointment_date_time::text adt,diagnosis,icd_code,medication_name,investigation_item_name inv,package_surgery_name psn,advised_admission_date::text aad from kx_prescription_records where uhid in (%s)",uh))
T("pharm",qin("select uhid,transaction_date_time::text tdt,patient_type pt,is_cancel_bill cb,item_details::text items from kx_op_pharmacy_billings where uhid in (%s)",uh))
json.dump(out,open(H+"raw_events.json","w"),default=str)
vm=q("select lower(brand_name) b,lower(generic_name) g,count(*) n from \"individuals-prescriptions__medications\" where generic_name is not null and btrim(generic_name)<>$$$$ and brand_name is not null group by 1,2")
json.dump(vm,open(H+"brandmap_raw.json","w")); print("brandmap",len(vm))
print("DONE")
