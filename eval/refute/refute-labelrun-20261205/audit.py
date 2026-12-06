# Refuter audit (read-only). Reads labelrun + labelbake files; writes only to the refute notes dir.
import os,sys,json,re,collections as C
RUN=os.path.expanduser('~/oc/fable/labelrun-20261205'); BB=os.path.expanduser('~/oc/fable/labelbake-20261204/')
NOTES=os.path.expanduser('~/oc/fable/refute-labelrun-20261205')
sys.path.insert(0,RUN+'/pylib')
from rapidfuzz import fuzz
R=os.path.expanduser('~/eta-data/prod-scribe-clips/vZmEPseTKP3vS3DrZzrv/')
def norm(s): return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9 +]',' ',(s or '').lower())).strip()
out=[]
def P(*a):
    s=' '.join(str(x) for x in a); out.append(s); print(s,flush=True)
L=[json.loads(l) for l in open(RUN+'/labels.jsonl')]
IT={}
for s in ('pilot','full'):
    for i in json.load(open(f'{RUN}/items_{s}.json'))['items']: IT[(s,i['id'])]=i
P('== 1 counts')
cons=C.Counter(r['consult_uid'] for r in L)
P('rows',len(L),'consults',len(cons),'train_use',dict(C.Counter(r['train_use'] for r in L)))
P('escalated consults',len({r['consult_uid'] for r in L if r['escalated']}),'by set',dict(C.Counter(s for s,c in {(r['set'],r['consult_uid']) for r in L if r['escalated']})))
P('decoy final yes',sum(1 for r in L if r['role']=='decoy' and r['final_spoken']=='yes'),'decoy rows',sum(r['role']=='decoy' for r in L))
P('items',len(IT),'uniq consult_uid in items',len({i['consult_uid'] for i in IT.values()}))
dup=C.Counter((r['consult_uid'],norm(r['term'])) for r in L); P('dup (consult,normterm) rows',sum(v-1 for v in dup.values() if v>1),[k for k,v in dup.items() if v>1][:5])
# rule recompute
bad=C.Counter()
for r in L:
    fs=r['final_spoken']; d=r['role']=='decoy'
    if fs=='yes' and not d: tu='positive'
    elif d and fs in ('no','unsure'): tu='negative'
    elif r['escalated'] and r['neon_spoken']=='no' and not d: tu='negative_confirmed'
    else: tu='exclude'
    if tu!=r['train_use']: bad[(r['train_use'],tu)]+=1
    if r['escalated'] and r['final_spoken']!=r['neon_spoken']: bad['final!=neon on escalated']+=1
    if not r['escalated'] and r['final_spoken']!=r['hydrogen_spoken']: bad['final!=h on non-esc']+=1
P('rule mismatches',dict(bad))
P('negatives that are decoy with final unsure',sum(1 for r in L if r['train_use']=='negative' and r['final_spoken']=='unsure'))
P('negative_confirmed by role',dict(C.Counter(r['role'] for r in L if r['train_use']=='negative_confirmed')))
P('exclude breakdown (role,esc,final)',dict(C.Counter((r['role'],r['escalated'],r['final_spoken']) for r in L if r['train_use']=='exclude')))
P('non-escalated non-decoy final=no (silently exclude)',sum(1 for r in L if not r['escalated'] and r['role']!='decoy' and r['final_spoken']=='no'))
P('empty/short/garbage terms',[(r['item'],r['term']) for r in L if len(norm(r['term']))<3 or not re.search('[a-z]{3}',norm(r['term']))][:20])
P('term type counts',dict(C.Counter(r['type'] for r in L)))
P('positives with t_sec None',sum(1 for r in L if r['train_use']=='positive' and r['t_sec'] is None))

P('== 2 VAD')
for s in ('pilot','full','all'):
    xs=[i for (ss,_),i in IT.items() if s in ('all',ss)]
    a=sum(i['audio_s'] for i in xs);k=sum(i['speech_s'] for i in xs)
    P(s,'n',len(xs),'audio_min %.1f speech_min %.1f removed %.1f%%'%(a/60,k/60,100*(1-k/a)))
P('consults audio<120s',[(i['id'],round(i['audio_s'])) for i in IT.values() if i['audio_s']<120])
P('consults with no windows',[i['id'] for i in IT.values() if not i['windows']])
tb=0
for i in IT.values():
    tm=i['tmap']; ln=sum(e-s for s,e,_ in tm)
    if abs(ln-i['speech_s'])>0.05: tb+=1
    for a,b in zip(tm,tm[1:]):
        if abs(a[1]-b[0])>1e-6 or b[2]<a[2]+(a[1]-a[0])-1e-6: tb+=1
P('tmap inconsistencies',tb)
def c2o(tmap,c):
    for cs,ce,os_ in tmap:
        if cs<=c<=ce: return os_+(c-cs)
    return None

P('== 3 windows / escalation (own aggregation)')
W={}
for s in ('pilot','full'):
    for st in ('h','n'):
        for l in open(f'{RUN}/win_{s}_{st}.jsonl'):
            o=json.loads(l); W.setdefault((s,st,o['item']),{})[o['w']]=o
for s in ('pilot','full'):
    for st in ('h','n'):
        rows=[w for (a,b,_),d in W.items() if a==s and b==st for w in d.values()]
        dupw=sum(1 for l in open(f'{RUN}/win_{s}_{st}.jsonl'))-len(rows)
        P(s,st,'windows',len(rows),'ok',sum(r['ok'] for r in rows),'dup lines',dupw,'errs',C.Counter(r['err'][:40] for r in rows if not r['ok']))
def own(s,st,iid):
    it=IT[(s,iid)]; d=W.get((s,st,iid),{}); miss=[]; lab={t['term']:set() for t in it['terms']}
    complete=True
    for wi in range(len(it['windows'])):
        r=d.get(wi)
        if not r or not r['ok']: complete=False; miss.append(wi); continue
        for t in it['terms']:
            x=r['result'].get(t['term'])
            if not x or not x['spoken']: complete=False
            else: lab[t['term']].add(x['spoken'])
    fin={}
    for t,v in lab.items(): fin[t]='yes' if 'yes' in v else 'unsure' if 'unsure' in v else 'no' if 'no' in v else None
    return fin,complete,miss
viol=[];escmis=[];neon_incomplete=[];termmiss=C.Counter()
LB=C.defaultdict(list)
for r in L: LB[(r['set'],r['item'])].append(r)
for (s,iid),it in IT.items():
    h,hc,hm=own(s,'h',iid)
    roles={t['term']:t['role'] for t in it['terms']}
    need=set()
    if any(v=='unsure' for v in h.values()): need.add('unsure')
    if any(roles[t]=='decoy' and v=='yes' for t,v in h.items()): need.add('canary_yes')
    if not hc: need.add('incomplete')
    lr=LB[(s,iid)]; esc=any(r['escalated'] for r in lr)
    if bool(need)!=esc: escmis.append((s,iid,sorted(need),esc))
    if esc:
        n,nc,nm=own(s,'n',iid)
        if not nc: neon_incomplete.append((s,iid,nm,sum(1 for v in n.values() if v is None)))
        for r in lr:
            if r['final_spoken']!=n.get(r['term']): viol.append((s,iid,r['term'],r['final_spoken'],n.get(r['term'])))
    else:
        for r in lr:
            if r['final_spoken']!=h.get(r['term']): viol.append((s,iid,r['term'],'H',r['final_spoken'],h.get(r['term'])))
    if len(lr)!=len(it['terms']): viol.append((s,iid,'rowcount',len(lr),len(it['terms'])))
P('escalation decision mismatches',len(escmis),escmis[:10])
P('final label != own recompute',len(viol),viol[:10])
P('escalated consults with incomplete Neon output',len(neon_incomplete),neon_incomplete[:10])
# per-window missing term keys (parse dropped terms)
drop=0;tot=0
for (s,st,iid),d in W.items():
    it=IT[(s,iid)]
    for r in d.values():
        if r['ok']:
            tot+=1; m=len(it['terms'])-len(r['result'])
            if m: drop+=1
P('ok windows missing >=1 term in parsed result',drop,'of',tot)
P('consult escalated reasons in labels',dict(C.Counter(tuple(r['escalation_reasons']) for r in L if r['escalated'] and r['term']==LB[(r['set'],r['item'])][0]['term'])))

P('== 4 pilot recompute')
def load(m): return {(r['item'],r['term']):r for r in map(json.loads,open(BB+f'results_{m}.jsonl')) if r['kind']=='consult'}
On,Cb,Nn,Ar=load('gemini-4-hydrogen'),load('gemini-4-carbon'),load('gemini-4-neon'),load('gemini-4-argon')
y=lambda d,k:d[k]['spoken']=='yes'
keys=[k for k in On if k in Cb and k in Nn and k in Ar]
REF={k:(y(Cb,k)+y(Nn,k)+y(Ar,k))>=2 for k in keys}
REFca={k:(y(Cb,k) and y(Ar,k)) for k in keys}   # Carbon AND Argon, no Neon
REFcora={k:(y(Cb,k) or y(Ar,k)) for k in keys}
pl=[r for r in L if r['set']=='pilot']
n=a3=0
for r in pl:
    k=(r['item'],r['term'])
    if k in On: n+=1; a3+=(r['hydrogen_spoken']==On[k]['spoken'])
P('batchH vs onlineH 3-class n',n,'agree %.4f'%(a3/n))
role={(r['item'],r['term']):r['role'] for r in pl}
pos=[r for r in pl if r['train_use']=='positive']
def pr(ref,rows,tag):
    tp=sum(1 for r in rows if ref.get((r['item'],r['term'])))
    nk=sum(1 for r in rows if (r['item'],r['term']) not in ref)
    rp=sum(1 for k,v in ref.items() if v and role.get(k)!='decoy')
    P(tag,'pos',len(rows),'tp',tp,'prec %.4f'%(tp/len(rows) if rows else 0),'notInRef',nk,'refpos',rp,'recall(all pos) %.4f'%(tp/rp if rp else 0))
pr(REF,pos,'REF C/N/A majority:')
pr(REFca,pos,'REF Carbon AND Argon:')
pr(REFcora,pos,'REF Carbon OR Argon:')
pe=[r for r in pos if r['escalated']]; pn=[r for r in pos if not r['escalated']]
pr(REF,pe,'  escalated-only positives, majority:'); pr(REFca,pe,'  escalated-only, C&A:')
pr(REF,pn,'  non-escalated positives, majority:')
# how many REF-positive votes rely on Neon
nd=sum(1 for k in keys if REF[k] and not (y(Cb,k) and y(Ar,k)))
P('REF positives that need Neon vote to reach majority',nd,'of',sum(REF.values()))
P('escalated pilot positives where REF true only thanks to Neon',sum(1 for r in pe if REF.get((r['item'],r['term'])) and not REFca.get((r['item'],r['term'])) ))
P('pilot escalated consults',sorted({r['item'] for r in pl if r['escalated']}))
# FPs
P('pilot FP (majority)',[(r['item'],r['term'],r['escalated']) for r in pos if not REF.get((r['item'],r['term']))])
json.dump(out,open(NOTES+'/audit_out_part1.json','w'))
