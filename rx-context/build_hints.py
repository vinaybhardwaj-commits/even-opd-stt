"""Per-consult doctor hint lists (no spend, no SQL). hints = doctor's drugs+investigations prescribed in the 90 days STRICTLY BEFORE the consult date
(never same-day, so never the consult's own Rx), ranked by count, top 30 items, brand + generic forms. Outputs hints_{train,frozen,fresh}.jsonl + REPORT.md."""
import sys,os,csv,json,re,glob,random,statistics,collections,datetime
sys.dont_write_bytecode=True
F='/home/eta/oc/fable/'; H=F+'v05-20261206/rxfix/work/'; sys.path.insert(0,H); import cands
core,cl=cands.core,cands.cl
# 1. consult -> (doctor, date)
M={}
for l in open('/home/eta/eta-data/consult/clips/index.jsonl'):
    r=json.loads(l)
    if r.get('consult_uid') and r.get('doctor_uid'): M[r['consult_uid']]=(r['doctor_uid'],r['ist_date'],'clips_index')
for f in glob.glob(F+'hist-windows/**/*.tsv',recursive=True):
    for r in csv.DictReader(open(f),delimiter='\t'):
        c=r.get('consult_uid')
        if c and r.get('doctor_uid') and c not in M: M[c]=(r['doctor_uid'],r['ist_day'],'hist_windows')
for f in glob.glob(F+'nextevent*/heldout*.tsv'):
    for r in csv.DictReader(open(f),delimiter='\t'):
        if r['consult_uid'] not in M: M[r['consult_uid']]=(r['doctor_id'],r['consult_at'][:10],'heldout_tsv')
# 2. consult sets
def uids(n): return {json.loads(l)['uid'] for f in ('main','dev') for l in open(F+f'v05-20261206/recipe/manifests/{n}/{f}.jsonl')}
train=uids('full_eval_b')|{json.loads(l)['uid'] for l in open(F+'v05-pool-20261206/out/pool_train.jsonl')}
frozen={l.strip() for l in open(F+'unified-v04-20261206/data/heldout_572.txt') if l.strip()}
fresh={r['consult_uid'] for r in csv.DictReader(open(F+'v05-pool-20261206/fresh_heldout_v06.tsv'),delimiter='\t')}
overlap={'train&frozen':len(train&frozen),'train&fresh':len(train&fresh),'frozen&fresh':len(frozen&fresh)}
# 3. doctor history items: (doctor,date,kind,key-forms,display,count)
# 3a. lexfix doctor-day CSVs (23 doctors, back to 2025-06)
HIST=collections.defaultdict(list)   # doctor -> rows
def forms_drug(brand,generic):
    f=[]; b=core(brand)
    if b: f.append(b)
    for p in re.split(r"[+/,]",generic or ''):
        c=core(p)
        if c and c not in f: f.append(c)
    return f
csv_docs=set()
for r in csv.DictReader(open(F+'lexfix-20261206/out/lexfix_doctor_day_drugs.csv')):
    fm=forms_drug(r['term'],r['generic_name']); csv_docs.add(r['doctor_uid'])
    if fm: HIST[r['doctor_uid']].append((r['d'],'drug',tuple(fm),fm[0],int(r['n'])))
for r in csv.DictReader(open(F+'lexfix-20261206/out/lexfix_doctor_day_inv.csv')):
    c=cl(r['term']); csv_docs.add(r['doctor_uid'])
    if len(c)>=3: HIST[r['doctor_uid']].append((r['d'],'test',(c,),c,int(r['n'])))
# 3b. fallback for doctors absent from the CSVs: SQL signed Rx since 2026-08-15 via consult->doctor (partial history, UNVERIFIED completeness)
OWN=collections.defaultdict(lambda:{'drug':[],'test':[]})   # consult -> own signed Rx items (forms tuples)
S=H+'sql/'
day={}
for r in csv.DictReader(open(S+'rxfix_meds_all.csv')):
    c=r['consult_uid']; fm=forms_drug(r['brand_name'],r['generic_name'])
    if not fm: continue
    OWN[c]['drug'].append(tuple(fm)); day.setdefault(c,r['timestamp'][:10])
    if c in M and M[c][0] not in csv_docs: HIST[M[c][0]].append((r['timestamp'][:10],'drug',tuple(fm),fm[0],1))
for r in csv.DictReader(open(S+'rxfix_inv_all.csv')):
    c=r['consult_uid']; n=cl(r['investigation__name'])
    if len(n)<3: continue
    OWN[c]['test'].append((n,))
    if c in M and M[c][0] not in csv_docs and c in day: HIST[M[c][0]].append((day[c],'test',(n,),n,1))
# 4. formulary decoy pool (drug brands with usage>0)
POOL=[]; seen=set()
for r in csv.DictReader(open(F+'lexfix-20261206/out/lexfix_formulary_medicines.csv')):
    try: u=int(r['usage_counter'] or 0)
    except: u=0
    b=core(r['brand_name'])
    if u>0 and len(b)>=5 and b not in seen: seen.add(b); POOL.append(b)
POOL.sort()
ALLTIME={d:{f for row in rows for f in row[2]} for d,rows in HIST.items()}
def d0(s): return datetime.date.fromisoformat(s[:10])
def hints_for(doc,date):
    lo=d0(date)-datetime.timedelta(days=90); hi=d0(date); cnt=collections.Counter(); disp={}
    for dt,kind,fm,name,n in HIST.get(doc,[]):
        if lo<=d0(dt)<hi:      # strictly before consult date, within 90 days
            cnt[(kind,fm)]+=n; disp[(kind,fm)]=name
    items=sorted(cnt.items(),key=lambda x:(-x[1],x[0][1]))[:30]
    return [{'kind':k[0],'forms':list(k[1]),'n':n} for k,n in items]
# 5. build
tier_rank=collections.Counter(M[u][0] for u in train if u in M); top10={d for d,_ in tier_rank.most_common(10)}
stats={}
for name,S_ in (('train',train),('frozen',frozen),('fresh',fresh)):
    out=open(H+f'context/hints_{name}.jsonl','w'); st=collections.Counter(); lens=[]; cov=collections.defaultdict(lambda:[0,0])
    for u in sorted(S_):
        if u not in M: st['no_doctor_mapping']+=1; out.write(json.dumps({'consult_uid':u,'doctor_uid':None,'date':None,'hints':[],'decoys':[]})+"\n"); continue
        doc,date,src=M[u]; items=hints_for(doc,date); st['consults']+=1
        hs=[]; 
        for it in items:
            for f in it['forms']:
                if f not in hs: hs.append(f)
        if not items: st['no_hint']+=1
        else: lens.append(len(items))
        hf={f for it in items for f in it['forms']}
        rng=random.Random(u); own={f for k in ('drug','test') for t in OWN[u][k] for f in t}
        dec=[]
        for b in rng.sample(POOL,min(len(POOL),60)):
            if b not in ALLTIME.get(doc,set()) and b not in own and b not in hf: dec.append(b)
            if len(dec)==3: break
        out.write(json.dumps({'consult_uid':u,'doctor_uid':doc,'date':date,'hints':hs,'hint_items':items,'decoys':dec})+"\n")
        if u in OWN and (OWN[u]['drug'] or OWN[u]['test']):
            st['with_own_rx']+=1; tier='top10' if doc in top10 else 'rest'
            for kind in ('drug','test'):
                for t in set(OWN[u][kind]):
                    hit=int(bool(set(t)&hf))
                    for key in (('all',),(kind,),(tier,),(kind,tier)): cov[key][0]+=hit; cov[key][1]+=1
    stats[name]=dict(st=dict(st),median_len=statistics.median(lens) if lens else None,cov={'/'.join(k):(v[0],v[1],round(v[0]/max(1,v[1]),3)) for k,v in cov.items()})
json.dump({'stats':stats,'overlap':overlap,'map_sources':collections.Counter(v[2] for v in M.values()),'csv_doctors':len(csv_docs),'top10_doctors':sorted(top10)},open(H+'context/stats.json','w'),indent=1,default=list)
print(json.dumps(stats,indent=0)[:3000]); print(overlap)
