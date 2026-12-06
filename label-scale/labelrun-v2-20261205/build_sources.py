# Writes sources.tsv + prod_extra.json. Needs linked_old.json (link_old.py).
import json,sys,os,glob,collections,subprocess
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-v2-20261205'))
sys.path.insert(0,os.path.expanduser('~/dev/eta-lab/studies/2026-09-24-surgery-30'))
import mb, lib
from lib import *
ns=lib.load_ns(); textents=ns['textents']
H=os.path.expanduser('~/oc/fable/labelrun-v2-20261205/')
LO=json.load(open(H+'linked_old.json')); items=LO['items']
B=os.path.expanduser('~/eta-data/consult/clips/')
last={}
for l in open(B+'index.jsonl'):
    try: d=json.loads(l)
    except Exception: continue
    last[d['consult_uid']]=d
st=collections.Counter(d['status'] for d in last.values())
cut=[d for d in last.values() if d['status']=='cut']
elig_old={u:v for u,v in items.items() if v['n_signed'] and v['minutes']>=2}
v1=json.load(open(os.path.expanduser('~/oc/fable/labelrun-20261205/items_pilot.json')))['items']+json.load(open(os.path.expanduser('~/oc/fable/labelrun-20261205/items_full.json')))['items']
v1u={i['consult_uid'] for i in v1}
# prod scribe
R2=os.path.expanduser('~/eta-data/prod-scribe-clips/vZmEPseTKP3vS3DrZzrv/')
ps={}
for f in glob.glob(R2+'*/*.transcript.json'):
    try: t=json.load(open(f))
    except Exception: continue
    cu=t.get('consult_uid')
    if cu: ps[cu]=dict(day=f.split('/')[-2],stem=os.path.basename(f)[:-len('.transcript.json')],dur=t.get('duration_s'),webm=os.path.exists(f[:-len('.transcript.json')]+'.webm'))
print('prod scribe consults',len(ps))
def q(sql):
    c,r,tr=mb.query(sql); return [dict(zip(c,x)) for x in r]
rx=[];U=sorted(ps)
for i in range(0,len(U),300):
    IN=','.join("'%s'"%u for u in U[i:i+300]); rx+=q('select uid,consult_uid,is_draft,updated_at,general_practitioner_prescription__plan_of_management::text pom from "individuals-prescriptions" where consult_uid in (%s)'%IN)
ch={}
for r in rx:
    if not r['is_draft'] and (r['consult_uid'] not in ch or (r['updated_at'] or '')>(ch[r['consult_uid']]['updated_at'] or '')): ch[r['consult_uid']]=r
meds=collections.defaultdict(list); ru=[r['uid'] for r in ch.values()]
for i in range(0,len(ru),300):
    IN=','.join("'%s'"%u for u in ru[i:i+300])
    for m in q('select _parent_id rx,brand_name,generic_name from "individuals-prescriptions__medications" where _parent_id in (%s)'%IN): meds[m['rx']].append(m)
extra={};n_sig=0
for cu,r in ch.items():
    lst=[]
    for m in meds.get(r['uid'],[]):
        e=drug_entry(m['brand_name'],m['generic_name'])
        if e: merge_into(lst,e,True,'signed_struct')
    try: ptxt=' '.join(strip_html(x.get('management_plan','')) for x in json.loads(r['pom'] or '[]'))
    except Exception: ptxt=strip_html(r['pom'] or '')
    for n,_ in textents(ptxt.lower()):
        merge_into(lst,dict(term=n[4:].capitalize(),type='drug',aliases=[n[4:]]),True,'signed_text')
    if not lst: continue
    n_sig+=1
    p=ps[cu]
    if cu in v1u or cu in elig_old or not p['webm'] or (p['dur'] or 0)<120: continue
    for o in lst: o['sources']=sorted(o['sources'])
    extra[cu]=dict(consult_uid=cu,day=p['day'],stem=p['stem'],dur=p['dur'],terms=sorted(lst,key=lambda o:o['term'])[:40])
json.dump(extra,open(H+'prod_extra.json','w'))
print('prod: nondraft rx',len(ch),'with signed drug',n_sig,'extra not in v1 and not in old-eligible',len(extra))
inold=len(v1u&set(elig_old))
hrs=lambda L:sum(L)/60
rows=[('source','path_or_remote','n_consults','has_consult_uid','date_range','audio_hours','linked_to_signed_rx','note')]
cd=sorted(d['ist_date'] for d in cut)
rows.append(('old_ETA cutter clips (room recorder, consult.flac)','~/eta-data/consult/clips (local 733 linked + R2 ea:eta-audio/consult-clips mirror)',len(cut),'yes (cutter consult_uid)',cd[0]+'..'+cd[-1],round(hrs([d.get('minutes') or 0 for d in cut]),1),'%d with any Rx by exact consult_uid; %d non-draft; %d with >=1 signed drug; %d eligible (>=2 min)'%(LO['with_any_rx'],LO['with_nondraft'],sum(1 for v in items.values() if v['n_signed']),len(elig_old)),'unlinked: %d cut consults have no Rx with this consult_uid'%(len(cut)-LO['with_any_rx'])))
rows.append(('  of which eligible for v2 labelling','',len(elig_old),'yes','%s..%s'%(min(v['ist_date'] for v in elig_old.values()),max(v['ist_date'] for v in elig_old.values())),round(hrs([v['minutes'] for v in elig_old.values()]),1),'yes','>=1 signed drug and >=2 min; %d also appear in v1 prod set (different recording)'%inold))
rows.append(('old_ETA cutter windows with no audio','clips/index.jsonl latest rows',sum(v for k,v in st.items() if k!='cut'),'yes (window uid)','2026-09-09..2026-12-02',0,'n/a','status: '+json.dumps(dict(st))))
pd=sorted(p['day'] for p in ps.values())
rows.append(('production scribe clips (webm + transcript.json)','~/eta-data/prod-scribe-clips/vZmEPseTKP3vS3DrZzrv/<date>',len(ps),'yes (transcript.json consult_uid)',pd[0]+'..'+pd[-1],round(sum((p['dur'] or 0) for p in ps.values())/3600,1),'%d non-draft Rx by exact consult_uid; %d with signed drug'%(len(ch),n_sig),'v1 set = %d consults (100 eligible); %d extra eligible not in v1/old; %d of the 100 also in old-ETA eligible'%(len(v1u),len(extra),inold)))
rows.append(('R2 ea:eta-audio/consult-clips','rclone ea:eta-audio/consult-clips (read-only list)','=cutter mirror','yes (path = cutter consult_uid)','2026-09-09..','same as cutter','same','mirror of cutter consult.flac; used as download source for the 3080 linked consults not on local disk'))
rows.append(('R2 ea:eta-audio clips/, bench/, encounters/, whisper-buffer/, counsel/, audio/, lab/','rclone ea:eta-audio','755 bench sessions, 63 enc_*.webm, 6 counsel','no','-','-','no','bench/OPD live sessions, whisper-buffer, financial-counsellor recordings: no consult_uid link -> not used'))
rows.append(('R2 eta-cold','~/.config/rclone-eta/r2.sh r2:eta-cold','dirs: t4/, _smoke/','no','-','-','no','cold vault of t4 lab data; no consult manifest with Rx link found'))
rows.append(('eta-data misc audio (hist, orphan-windows, who-is-speaking, surgery-review-v2, vp-consult-work, clips-07oct)','~/eta-data/*','~230 clips','no','-','-','no','research clips, no consult_uid->Rx manifest'))
rows.append(('presc-map.json (cutter clip-index, Oct)','~/eta-data/consult/clip-index/presc-map.json',449,'yes','2026-10-03..2026-10-11','-','yes (warehouse_prescription_uid)','all 449 already in the exact consult_uid join except 3; those 3 had Rx uids absent from DB13 -> adds 0'))
open(H+'sources.tsv','w').write('\n'.join('\t'.join(map(str,r)) for r in rows)+'\n')
print(open(H+'sources.tsv').read())
