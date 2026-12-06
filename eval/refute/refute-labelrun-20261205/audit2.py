# Refuter audit part 2 (read-only): time mapping, decoys, integrity, privacy scan
import os,sys,json,re,collections as C
RUN=os.path.expanduser('~/oc/fable/labelrun-20261205'); NOTES=os.path.expanduser('~/oc/fable/refute-labelrun-20261205')
sys.path.insert(0,RUN); sys.path.insert(0,RUN+'/pylib')
import lib
from rapidfuzz import fuzz
R=lib.R; norm=lib.norm
def P(*a): print(' '.join(str(x) for x in a),flush=True)
L=[json.loads(l) for l in open(RUN+'/labels.jsonl')]
IT={}
for s in ('pilot','full'):
    for i in json.load(open(f'{RUN}/items_{s}.json'))['items']: IT[i['consult_uid']]=dict(i,set=s)
M=json.load(open(RUN+'/stem_map.json')); cu2stem={v[0]:(k,v[1]) for k,v in M.items()}
def o2c(tmap,o):
    for cs,ce,os_ in tmap:
        if os_<=o<=os_+(ce-cs): return cs+(o-os_)
    return None
P('== A time mapping: all positives with t_sec, matched against Saaras entries')
res=[];detail=[]
for r in L:
    if r['train_use']!='positive' or r['t_sec'] is None: continue
    it=IT[r['consult_uid']]; stem,day=cu2stem[r['consult_uid']]
    tr=json.load(open(R+day+'/'+stem+'.transcript.json'))
    al=[a for a in r['aliases']+[r['term'].lower()] if len(a)>=4]
    if not al: continue
    hits=[]
    for e in tr['entries']+tr['english_entries']:
        tx=(e.get('text') or '').lower()
        if any(fuzz.partial_ratio(a,tx)>=85 for a in al): hits.append(e['start_s'])
    if not hits: continue
    t=r['t_sec']; c=o2c(it['tmap'],t)
    dmap=min(abs(h-t) for h in hits); dnaive=min(abs(h-c) for h in hits) if c is not None else None
    res.append((dmap,dnaive,t-(c or t)))
    detail.append(dict(consult=r['consult_uid'][:8],item=r['item'],term=r['term'],t_sec_orig=round(t,1),t_compressed=round(c,1) if c is not None else None,shift=round(t-c,1) if c is not None else None,nearest_saaras_orig=round(min(hits,key=lambda h:abs(h-t)),1),err_mapped=round(dmap,1),err_if_unmapped=round(dnaive,1) if dnaive is not None else None))
import statistics as st
P('positives with Saaras alias hit',len(res))
dm=[x[0] for x in res]; dn=[x[1] for x in res if x[1] is not None]; sh=[x[2] for x in res]
P('median |t - nearest Saaras hit| mapped %.1fs; within 30s %d/%d'%(st.median(dm),sum(d<=30 for d in dm),len(dm)))
P('median if t were left in compressed time %.1fs; within 30s %d/%d'%(st.median(dn),sum(d<=30 for d in dn),len(dn)))
big=[d for d in detail if d['shift'] and d['shift']>60]
P('cases with removed-silence shift >60s',len(big),'; of those mapped within 30s',sum(d['err_mapped']<=30 for d in big),'unmapped within 30s',sum((d['err_if_unmapped'] or 1e9)<=30 for d in big))
for d in sorted(big,key=lambda d:-d['shift'])[:5]: P('  ',json.dumps(d))
json.dump(detail,open(NOTES+'/timemap_detail.json','w'),indent=0)

P('== B decoys')
allc=lib.build_all()
pool=C.defaultdict(set)
for cu,c in allc.items():
    for t in c['terms']: pool[norm(t['term'])].add(cu)
cnt=C.Counter();ex=[]
for cu,it in IT.items():
    c=allc[cu]; own=[t for t in it['terms'] if t['role']!='decoy']; dec=[t for t in it['terms'] if t['role']=='decoy']
    cnt['decoys']+=len(dec)
    if len(dec)!=5: cnt['consult_not_5_decoys']+=1
    own_al=[a for t in own for a in t['aliases']+[norm(t['term'])] if len(a)>=4]
    for d in dec:
        n=norm(d['term'])
        if any(n==norm(o['term']) for o in own): cnt['decoy==own term']+=1; ex.append(('own',it['id'],d['term']))
        if any(fuzz.partial_ratio(a,b)>=85 or fuzz.partial_ratio(b,a)>=85 for a in d['aliases'] if len(a)>=4 for b in own_al): cnt['decoy~own alias']+=1; ex.append(('ownfz',it['id'],d['term']))
        if lib.fuzzy_in(c['ttxt'],d['aliases']+[d['term'].lower()]): cnt['decoy in Saaras text']+=1; ex.append(('ttxt',it['id'],d['term']))
        src=pool.get(n,set())-{cu}
        if not src: cnt['decoy with no other source consult']+=1
        if cu in pool.get(n,set()): cnt['decoy also in own full (uncapped?) list']+=1
    # tr json consult uid check
    stem,day=cu2stem[cu]; tr=json.load(open(R+day+'/'+stem+'.transcript.json'))
    if tr.get('consult_uid')!=cu: cnt['transcript consult_uid mismatch']+=1
    if tr.get('duration_s') and abs(tr['duration_s']-it['audio_s'])>30: cnt['transcript dur vs audio >30s']+=1; ex.append(('dur',it['id'],round(tr['duration_s']),round(it['audio_s'])))
    if c['rx_uid'] is None: cnt['no rx row']+=1
P(dict(cnt)); P('examples',ex[:15])
# rx chosen is a draft (signed terms may come from a draft rx)
F=json.load(open(RUN+'/fetched.json')); rx={r['uid']:r for r in F['rx']}
byc=C.defaultdict(list)
for r in F['rx']: byc[r['consult_uid']].append(r)
d=[cu for cu in IT if allc[cu]['rx_uid'] and rx[allc[cu]['rx_uid']]['is_draft'] in (True,'true',1)]
P('consults whose "signed" source rx is_draft=True',len(d),[IT[x]['id'] for x in d][:10])
P('consults with >1 rx row',sum(1 for cu in IT if len(byc[cu])>1))
# write patient-leak input: consult uids and decoy sources
json.dump({cu:{'decoys':{t['term']:sorted(pool.get(norm(t['term']),set())-{cu}) for t in IT[cu]['terms'] if t['role']=='decoy'}} for cu in IT},open(NOTES+'/decoy_sources.json','w'))
P('== C integrity extras')
dup=C.Counter((r['consult_uid'],norm(r['term'])) for r in L)
for k,v in dup.items():
    if v>1: P('dup',IT[k[0]]['id'],[(r['term'],r['role'],r['train_use']) for r in L if r['consult_uid']==k[0] and norm(r['term'])==k[1]])
odd=[(r['item'],r['term'],r['train_use']) for r in L if re.search(r'\(|mentioned|staff|patient|unclear|unknown|\?|repeat|package|nil|none|normal',r['term'],re.I)]
P('suspicious term names',len(odd),odd[:25])
P('positives by type',dict(C.Counter(r['type'] for r in L if r['train_use']=='positive')))
P('== D privacy scan')
ha=[r['heard_as'] for r in L if r['heard_as']]
P('rows with heard_as',len(ha),'max len',max(map(len,ha)))
nonterm=[(r['item'],r['heard_as']) for r in L if r['heard_as'] and len(r['heard_as'].split())>=4]
P('heard_as >=4 words',len(nonterm))
json.dump(nonterm,open(NOTES+'/heard_as_long.json','w'),indent=0)
P('label keys',sorted(L[0].keys()))
