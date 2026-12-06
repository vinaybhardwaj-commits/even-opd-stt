import json,re,unicodedata,hashlib,collections,sys,os
F=os.path.expanduser('~/oc/fable')
def norm(t):
    t=unicodedata.normalize('NFC',t)
    t=''.join(' ' if unicodedata.category(c)[0] in 'PSC' and c!="'" else c for c in t)  # never [^\w]: keeps Indic vowel signs (Mc/Mn)
    return re.sub(r'\s+',' ',t).strip()
LAT=re.compile(r'[A-Za-z]{3,}')
ho=[l.rstrip('\n').split('\t') for l in open(F+'/nextevent-v2-20261205/heldout600.tsv')]
h=ho[0]; hi={k:i for i,k in enumerate(h)}
HO_UID={r[hi['consult_uid']] for r in ho[1:]}; HO_PAT={r[hi['patient_key']] for r in ho[1:]}
sp=[l.rstrip('\n').split('\t') for l in open(F+'/labelrun-v2-20261205/split.tsv')]
U2P={r[0]:r[2] for r in sp[1:]}; PSPLIT={r[2]:r[3] for r in sp[1:]}
TESTP={p for p,s in PSPLIT.items() if s=='test'}
for l in open(F+'/sttft-v3-20261205/data/index.jsonl'):
    o=json.loads(l); U2P.setdefault(o['consult_uid'],o['patient_key'])
try:
    for k,v in json.load(open(F+'/sttft-v3-20261205/labels_v3/patient_map.json')).items(): U2P.setdefault(k,v)
except Exception as e: print('patient_map skipped',e)
PK=json.load(open(F+'/v03-pool-20261206/data/pool_keys.json')); POOLCLEAN={}
for k,v in PK.items():
    if v.get('class')=='clean' and v.get('keys') and len(set(v['keys']))==1: POOLCLEAN[k]=v['keys'][0]; U2P.setdefault(k,v['keys'][0])
DEC=collections.defaultdict(list)
for l in open(F+'/sttft-v3-20261205/data/window_decisions.jsonl'):
    o=json.loads(l)
    if o.get('changed') and o.get('final') and o['decision'] in ('replace','splice'): DEC[o['uid']].append((o['t0'],o['t1'],o['final']))
EXCL_P=HO_PAT|TESTP
def is_dev(pat,uid):
    if pat and PSPLIT.get(pat)=='dev': return True
    k=pat or uid; return int(hashlib.md5(k.encode()).hexdigest(),16)%100<2
rep=collections.Counter(); wins=[]; seen=set()
# --- Indic: pack consecutive utts of a consult into <=30 s windows (audio = parts, concatenated with the real gap at load time)
byu=collections.defaultdict(list)
for src,p,ad in (('v02','sttft-v3-20261205/data/utts.jsonl','sttft-v3-20261205/data/audio'),('v03','v03-pool-20261206/data/utts.jsonl','v03-pool-20261206/data/audio')):
    for l in open(F+'/'+p):
        d=json.loads(l)
        if d['id'] in seen: continue
        if src=='v03' and d['uid'] not in POOLCLEAN: rep['v03_nonclean_dropped_utts']+=1; continue
        seen.add(d['id']); d['_ad']=F+'/'+ad; d['_src']=src; byu[d['uid']].append(d)
for uid,L in byu.items():
    pat=U2P.get(uid)
    if uid in HO_UID or (pat and pat in EXCL_P): rep['indic_excluded_utts']+=len(L); continue
    if pat is None: rep['indic_unmapped_dropped_consults']+=1; rep['indic_unmapped_dropped_utts']+=len(L); continue
    L.sort(key=lambda d:d['t0']); mem_of={}; units=[]
    for D in sorted(DEC.get(uid,[])):
        mem=[k for k,x in enumerate(L) if x['t0']>=D[0]-0.5 and x['t1']<=D[1]+0.5 and k not in mem_of]
        if mem and D[1]-D[0]<=30:
            for k in mem: mem_of[k]=D
    seen_D=set()
    for k,x in enumerate(L):
        if k in mem_of:
            D=mem_of[k]
            if D in seen_D: continue
            seen_D.add(D); ut=[L[j] for j in range(len(L)) if mem_of.get(j)==D]
            units.append(dict(t0=ut[0]['t0'],t1=ut[-1]['t1'],text=D[2],utts=ut,neon=True)); rep['neon_units_applied']+=1
        else: units.append(dict(t0=x['t0'],t1=x['t1'],text=x.get('saaras_text') or x['text'],utts=[x],neon=False))
    cur=[]
    def flush():
        global cur
        if not cur: return
        txt=norm(' '.join(u['text'] for u in cur)); ut=[x for u in cur for x in u['utts']]
        if txt:
            if any(u['neon'] for u in cur): rep['indic_windows_changed_by_neon']+=1
            wins.append(dict(id=ut[0]['id']+'+%d'%len(ut),uid=uid,patient_key=pat,lang=ut[0]['lang'],dur=round(cur[-1]['t1']-cur[0]['t0'],2),text=txt,
              parts=[dict(path='%s/%s/%s.flac'%(x['_ad'],uid,x['id']),t0=x['t0'],t1=x['t1']) for x in ut],src=ut[0]['_src'],split='dev' if is_dev(pat,uid) else 'train'))
        cur=[]
    for u in units:
        if cur and (u['t1']-cur[0]['t0']>30 or u['t0']-cur[-1]['t1']>2.0): flush()
        cur.append(u)
    flush()
# --- English: whisperft windows (read only)
for fn in ('cand_train.jsonl','cand_dev.jsonl'):
    for l in open(F+'/whisperft-20261206/data/'+fn):
        d=json.loads(l)
        if d['uid'] in HO_UID or d.get('patient_key') in EXCL_P: rep['en_excluded']+=1; continue
        txt=norm(d['text'])
        if not txt: continue
        wins.append(dict(id=d['id'],uid=d['uid'],patient_key=d.get('patient_key'),lang='en',dur=d['dur'],text=txt,parts=[dict(path=F+'/whisperft-20261206/data/audio/%s/%s.wav'%(d['uid'],d['id']),t0=0,t1=d['dur'])],src='whisperft',split=d['split'] if d['split'] in('train','dev') else 'train'))
n0=len(wins); wins=[w for w in wins if all(os.path.exists(p['path']) for p in w['parts'])]; rep['windows_dropped_missing_audio']=n0-len(wins)
# --- assertions: no held-out consult or patient anywhere
for w in wins:
    assert w['uid'] not in HO_UID and (w['patient_key'] is None or w['patient_key'] not in EXCL_P),w['id']
hrs=collections.Counter(); lat=collections.Counter(); n=collections.Counter()
for w in wins:
    k=w['lang']+'/'+w['split']; hrs[k]+=w['dur']/3600; n[k]+=1; lat[k]+=bool(LAT.search(w['text']))
for sp_ in ('train','dev'):
    with open(f'{os.path.expanduser("~/oc/fable/unified-v04-20261206")}/data/{sp_}.jsonl','w') as f:
        for w in wins:
            if w['split']==sp_: f.write(json.dumps(w,ensure_ascii=False)+'\n')
with open(os.path.expanduser('~/oc/fable/unified-v04-20261206/data/latin_text.txt'),'w') as f:
    for w in wins:
        if w['split']=='train':
            for m in re.findall(r'[A-Za-z][A-Za-z0-9\' -]*',w['text']): f.write(m.strip()+'\n')
rep['v03_clean_consults_admitted']=len({w['uid'] for w in wins if w['src']=='v03'}); rep['v03_hours_admitted']=round(sum(w['dur'] for w in wins if w['src']=='v03')/3600,1)
rep['assert_heldout_consults_remaining']=sum(w['uid'] in HO_UID for w in wins); rep['assert_heldout_patients_remaining']=sum(w['patient_key'] in HO_PAT for w in wins); rep['assert_test_patients_remaining']=sum(w['patient_key'] in TESTP for w in wins)
R={'hours':{k:round(v,1) for k,v in sorted(hrs.items())},'windows':dict(n),'latin_share':{k:round(lat[k]/n[k],3) for k in n},
   'latin_share_nonEnglish_train':round(sum(lat[k] for k in n if k.endswith('/train') and not k.startswith('en'))/max(1,sum(n[k] for k in n if k.endswith('/train') and not k.startswith('en'))),3),'excluded':dict(rep),
   'held_out_consults':len(HO_UID),'held_out_patients':len(HO_PAT),'test_patients':len(TESTP)}
json.dump(R,open(os.path.expanduser('~/oc/fable/unified-v04-20261206/data/report.json'),'w'),indent=1); print(json.dumps(R,indent=1)); print('BUILD_DATA_DONE')
