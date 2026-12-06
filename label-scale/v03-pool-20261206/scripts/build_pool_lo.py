"""v0.3 pool step 3: signed-Rx drug terms for pool universe consults (same logic as labelrun-v2/link_old.py, read-only Metabase). A pqm clip uses the Rx of the consult its queue step maps to.
Writes data/linked_pool.json {items:{uid:{...}}} with the linked_old item schema."""
import sys,os,json,collections
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from common import *
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-v2-20261205')); sys.path.insert(0,os.path.expanduser('~/dev/eta-lab/studies/2026-09-24-surgery-30'))
import mb, lib
from lib import *
def _load_ns_tolerant():
    # lib.load_ns() reads 139 prod-scribe prescription files for a document-frequency filter; 20 of them (2026-11-18..20) were deleted on 6 Dec 01:17. Skip the missing files (DF slightly lower for those 20 docs).
    cwd=os.getcwd(); os.chdir(lib.RX)
    try:
        src=open(lib.RX+'/analyse.py').read().split('# finals')[0]
        a="    _d=json.load(open(R+_day+'/prescriptions/'+_stem+'.prescription.json'))"; assert a in src
        src=src.replace(a,"    try: _d=json.load(open(R+_day+'/prescriptions/'+_stem+'.prescription.json'))\n    except FileNotFoundError: continue")
        ns={'__name__':'ax'}; exec(compile(src,'analyse_head','exec'),ns)
    finally: os.chdir(cwd)
    return ns
ns=_load_ns_tolerant(); textents=ns['textents']
U=json.load(open(W+"data/universe.json")); K=json.load(open(W+"data/pool_keys.json"))
tg={}
for r in tsv(os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/targets_clean.tsv"))+tsv(os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/targets_unknown.tsv")): tg[r["consult_uid"]]=r
cl={}
for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
    if l.strip():
        try: d=json.loads(l)
        except Exception: continue
        cl[d["consult_uid"]]=d
def q(sql):
    c,r,tr=mb.query(sql); assert not tr,'truncated'; return [dict(zip(c,x)) for x in r]
rxc={u:(u if K[u]["rx_direct"] else K[u]["mapped_consult"]) for u in U if K[u]["rx_direct"] or K[u]["rx_via_step"]}
cons=sorted(set(rxc.values())); rx=[]
for i in range(0,len(cons),400):
    IN=','.join("'%s'"%u for u in cons[i:i+400])
    rx+=q('select uid,consult_uid,type_of_prescription t,is_draft,updated_at,general_practitioner_prescription__plan_of_management::text pom from "individuals-prescriptions" where consult_uid in (%s)'%IN)
byc=collections.defaultdict(list)
for r in rx: byc[r['consult_uid']].append(r)
chosen={}
for cu,L in byc.items():
    nd=[r for r in L if not r['is_draft']]
    if nd: chosen[cu]=sorted(nd,key=lambda r:r['updated_at'] or '')[-1]
meds=collections.defaultdict(list); ru=[r['uid'] for r in chosen.values()]
for i in range(0,len(ru),400):
    IN=','.join("'%s'"%u for u in ru[i:i+400])
    for m in q('select _parent_id rx,brand_name,generic_name from "individuals-prescriptions__medications" where _parent_id in (%s)'%IN): meds[m['rx']].append(m)
out={}; rep=collections.Counter()
for u,cu in rxc.items():
    if cu not in chosen: rep["only_draft_or_none"]+=1; continue
    r=chosen[cu]; lst=[]
    for m in meds.get(r['uid'],[]):
        e=drug_entry(m['brand_name'],m['generic_name'])
        if e: merge_into(lst,e,True,'signed_struct')
    try: ptxt=' '.join(strip_html(x.get('management_plan','')) for x in json.loads(r['pom'] or '[]'))
    except Exception: ptxt=strip_html(r['pom'] or '')
    for n,_ in textents(ptxt.lower()):
        w=n[4:]; merge_into(lst,dict(term=w.capitalize(),type='drug',aliases=[w]),True,'signed_text')
    for o in lst: o['sources']=sorted(o['sources'])
    lst.sort(key=lambda o:o['term']); lst=lst[:40]
    d=cl.get(u,{}); path=tg[u]["clip_path"]; mins=d.get('minutes') or float(tg[u]["audio_min"])
    out[u]=dict(consult_uid=u,rx_uid=r['uid'],rx_consult=cu,terms=lst,n_signed=len(lst),path=path,ist_date=path.split("/")[0],minutes=float(mins),close_reason=d.get('close_reason'),rule=d.get('rule'),r2_prefix="consult-clips/"+path,bytes=(d.get('bytes') or {}))
    rep["signed_rx"]+=1; rep["with_signed_terms"]+=int(bool(lst))
rep["universe"]=len(U); rep["rx_candidates"]=len(rxc)
json.dump(dict(items=out),open(W+"data/linked_pool.json","w")); print(dict(rep))
