# Builds linked_old.json: old-ETA (cutter) consults whose consult_uid exactly equals individuals-prescriptions.consult_uid,
# with signed drug terms (structured medication rows + plan_of_management text parse, same logic as v1 lib.build_all).
import json,sys,os,collections
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-v2-20261205'))
sys.path.insert(0,os.path.expanduser('~/dev/eta-lab/studies/2026-09-24-surgery-30'))
import mb, lib
from lib import *
ns=lib.load_ns(); textents=ns['textents']
B=os.path.expanduser('~/eta-data/consult/clips/')
last={}
for l in open(B+'index.jsonl'):
    try: d=json.loads(l)
    except Exception: continue
    last[d['consult_uid']]=d
cut={u:d for u,d in last.items() if d.get('status')=='cut'}
uids=sorted(cut)
def q(sql):
    c,r,tr=mb.query(sql)
    assert not tr,'truncated'
    return [dict(zip(c,x)) for x in r]
rx=[]
for i in range(0,len(uids),400):
    IN=','.join("'%s'"%u for u in uids[i:i+400])
    rx+=q('select uid,consult_uid,type_of_prescription t,is_draft,updated_at,general_practitioner_prescription__plan_of_management::text pom from "individuals-prescriptions" where consult_uid in (%s)'%IN)
print('rx rows',len(rx))
byc=collections.defaultdict(list)
for r in rx: byc[r['consult_uid']].append(r)
chosen={}
for cu,L in byc.items():
    nd=[r for r in L if not r['is_draft']]
    if nd: chosen[cu]=sorted(nd,key=lambda r:r['updated_at'] or '')[-1]
meds=collections.defaultdict(list)
ru=[r['uid'] for r in chosen.values()]
for i in range(0,len(ru),400):
    IN=','.join("'%s'"%u for u in ru[i:i+400])
    for m in q('select _parent_id rx,brand_name,generic_name from "individuals-prescriptions__medications" where _parent_id in (%s)'%IN): meds[m['rx']].append(m)
out={}
for cu,r in chosen.items():
    lst=[]
    for m in meds.get(r['uid'],[]):
        e=drug_entry(m['brand_name'],m['generic_name'])
        if e: merge_into(lst,e,True,'signed_struct')
    try: ptxt=' '.join(strip_html(x.get('management_plan','')) for x in json.loads(r['pom'] or '[]'))
    except Exception: ptxt=strip_html(r['pom'] or '')
    for n,_ in textents(ptxt.lower()):
        w=n[4:]; merge_into(lst,dict(term=w.capitalize(),type='drug',aliases=[w]),True,'signed_text')
    for o in lst: o['sources']=sorted(o['sources'])
    lst.sort(key=lambda o:o['term']); lst=lst[:40]
    d=cut[cu]
    out[cu]=dict(consult_uid=cu,rx_uid=r['uid'],terms=lst,n_signed=len(lst),path=d['path'],ist_date=d['ist_date'],minutes=d.get('minutes') or 0,close_reason=d.get('close_reason'),rule=d.get('rule'),r2_prefix=(d.get('r2') or {}).get('prefix'),bytes=(d.get('bytes') or {}).get('consult.flac'))
json.dump(dict(cut_total=len(cut),with_any_rx=len(byc),with_nondraft=len(chosen),items=out),open('linked_old.json','w'))
print('cut',len(cut),'any rx',len(byc),'nondraft',len(chosen),'with >=1 signed drug',sum(1 for v in out.values() if v['n_signed']),'and >=2min',sum(1 for v in out.values() if v['n_signed'] and v['minutes']>=2))
print('signed drugs total',sum(v['n_signed'] for v in out.values()),'by source',collections.Counter(s for v in out.values() for t in v['terms'] for s in t['sources']))
