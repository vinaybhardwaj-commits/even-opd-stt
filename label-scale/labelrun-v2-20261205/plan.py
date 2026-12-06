# Builds plan.json: ordered list of new consults to prep (old-ETA linked + extra prod-scribe), with signed terms + 5 canary decoys.
import sys,os,json,random,collections
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-v2-20261205'))
import lib
from lib import *
SEED=20261204
H=os.path.expanduser('~/oc/fable/labelrun-v2-20261205/')
def make_decoys(cu,own,ttxt,pool):
    r2=random.Random(f'{SEED}-{cu}')
    own_al=[a for t in own for a in t['aliases']+[norm(t['term'])]]
    quota=['drug','drug','drug','dx','test']
    cand=[x for x in pool if x[0]!=cu]; r2.shuffle(cand)
    dec=[];used=set()
    def ok(t):
        if norm(t['term']) in used: return False
        al=[a for a in t['aliases'] if len(a)>=4]
        if not al or len(t['term'])<4: return False
        if any(norm(t['term'])==norm(o['term']) for o in own): return False
        for a in al:
            for b in own_al:
                if len(b)>=4 and (fuzz.partial_ratio(a,b)>=85 or fuzz.partial_ratio(b,a)>=85): return False
        if ttxt and fuzzy_in(ttxt,t['aliases']+[t['term'].lower()]): return False
        return True
    for typ in quota+['any']*5:
        for _,t in cand:
            if len(dec)>=5: break
            if typ!='any' and t['type']!=typ: continue
            if ok(t):
                dec.append(dict(term=t['term'],type=t['type'],aliases=t['aliases'],signed=False,sources=['decoy'],role='decoy')); used.add(norm(t['term'])); break
    assert len(dec)==5,(cu,len(dec))
    terms=[dict(term=t['term'],type=t['type'],aliases=t['aliases'],signed=True,sources=t['sources'],role='signed') for t in own]+dec
    r2.shuffle(terms); return terms
allc=lib.build_all()
pool=[(cu,t) for cu,c in allc.items() for t in c['terms']]; pool.sort(key=lambda x:(x[0],x[1]['term']))
LO=json.load(open(H+'linked_old.json'))['items']; EX=json.load(open(H+'prod_extra.json'))
v1u={i['consult_uid'] for s in ('pilot','full') for i in json.load(open(os.path.expanduser('~/oc/fable/labelrun-20261205/items_%s.json'%s)))['items']}
R=lib.R
ent=[]
for cu,v in sorted(LO.items()):
    if not v['n_signed'] or v['minutes']<2: continue
    # plan text of the signed Rx is not kept; own terms' aliases are checked for decoy collisions
    ent.append(dict(consult_uid=cu,source='old_eta',minutes=v['minutes'],own=v['terms'],ttxt='',audio=dict(kind='cutter',path=v['path'],r2_prefix=v['r2_prefix'],ist_date=v['ist_date'])))
for cu,v in sorted(EX.items()):
    tr=json.load(open(R+v['day']+'/'+v['stem']+'.transcript.json'))
    ttxt=' '.join([tr.get('english') or '',tr.get('transcript') or '']+[e.get('text','') for e in tr.get('entries',[])]+[e.get('text','') for e in tr.get('english_entries',[])]).lower()
    ent.append(dict(consult_uid=cu,source='prod_scribe_extra',minutes=(v['dur'] or 0)/60,own=v['terms'],ttxt=ttxt,audio=dict(kind='webm',path=R+v['day']+'/'+v['stem']+'.webm',ist_date=v['day'])))
random.Random(SEED).shuffle(ent)
ent.sort(key=lambda e:e['minutes']>45)   # stable: long (>45 min) consults last
plan=[]
for k,e in enumerate(ent):
    e['id']='o%04d'%(k+1)
    e['terms']=make_decoys(e['consult_uid'],e['own'],e['ttxt'],pool)
    del e['own'],e['ttxt']; plan.append(e)
json.dump(plan,open(H+'plan.json','w'))
print('plan',len(plan),collections.Counter(e['source'] for e in plan),'long',sum(e['minutes']>45 for e in plan),'first long idx',next((i for i,e in enumerate(plan) if e['minutes']>45),None))
