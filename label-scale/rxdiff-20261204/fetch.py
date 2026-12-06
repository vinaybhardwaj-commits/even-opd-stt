import json,sys,os,time
sys.path.insert(0,os.path.expanduser('~/dev/eta-lab/studies/2026-09-24-surgery-30'))
import mb
m=json.load(open('stem_map.json'))
uids=sorted({v[0] for v in m.values()})
IN=','.join("'%s'"%u for u in uids)
def q(name,sql):
    t=time.time();c,r,tr=mb.query(sql);print(name,len(r),'trunc' if tr else '','%.1fs'%(time.time()-t));return [dict(zip(c,x)) for x in r]
out={}
out['rx']=q('rx','select uid,consult_uid,type_of_prescription t,is_draft,updated_at,"timestamp" ts,general_practitioner_prescription__plan_of_management::text pom from "individuals-prescriptions" where consult_uid in (%s)'%IN)
RX=','.join("'%s'"%r['uid'] for r in out['rx'])
out['med']=q('med','select _parent_id rx,brand_name,generic_name,strength,dosage,frequency,duration,ai_metadata__ai_filled aif from "individuals-prescriptions__medications" where _parent_id in (%s)'%RX)
for tn in ('diagnoses__medicines','assessments__diagnosis__medicines'):
    try:
        out[tn]=q(tn,'select p.uid rx,d.brand_name,d.generic_name,d.strength,d.dosage,d.frequency,d.ai_metadata__ai_filled aif from "individuals-prescriptions__%s" d join "individuals-prescriptions" p on d._parent_id=p.uid where p.uid in (%s)'%(tn,RX))
    except BaseException as e: print(tn,'ERR',str(e)[:150]);out[tn]=[]
out['vocab']=q('vocab','select lower(generic_name) g,lower(brand_name) b,count(*) n from "individuals-prescriptions__medications" where _create_time>=\'2026-06-01\' group by 1,2 order by 3 desc limit 1900')
json.dump(out,open('fetched.json','w'),default=str)
