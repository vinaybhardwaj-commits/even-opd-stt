# patient_map.json: consult_uid -> sha256(patient_uid)[:12] via individuals-prescriptions._parent_id (read-only Metabase DB13)
import sys,os,json,hashlib,collections
sys.path.insert(0,os.path.expanduser('~/dev/eta-lab/studies/2026-09-24-surgery-30'))
import mb
H=os.path.expanduser('~/oc/fable/labelrun-v2-20261205/')
u=set(e['consult_uid'] for e in json.load(open(H+'plan.json')))
for s in ('pilot','prod'): u|={i['consult_uid'] for i in json.load(open(H+f'items_{s}.json'))['items']}
u|=set(json.load(open(H+'stem_map.json')).values().__iter__().__next__()[:1]) if False else set()
M=json.load(open(H+'stem_map.json')); u|={v[0] for v in M.values()}
u=sorted(u); out={}; raw=collections.defaultdict(set)
for i in range(0,len(u),400):
    IN=','.join("'%s'"%x for x in u[i:i+400])
    c,r,tr=mb.query('select consult_uid,_parent_id from "individuals-prescriptions" where consult_uid in (%s) and _parent_id is not null'%IN)
    for cu,p in r: raw[cu].add(p)
for cu,ps in raw.items(): out[cu]=hashlib.sha256(sorted(ps)[0].encode()).hexdigest()[:12]
json.dump(out,open(H+'patient_map.json','w'))
multi=sum(1 for v in raw.values() if len(v)>1)
print('consults',len(u),'with patient',len(out),'multi-patient consults',multi,'distinct patients',len(set(out.values())))
