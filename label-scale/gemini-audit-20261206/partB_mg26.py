import sys,os,glob,random,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
from concurrent.futures import ThreadPoolExecutor
m=sys.argv[1]; model=MODELS[m]
F=os.path.expanduser('~/oc/fable/'); sys.path.insert(0,F+'termmetrics-v2-20261206')
import tm2
from tm2 import tsv,NV2,engine_path,load_words
ENG=['saaras','ft_v2_nohint','mini_ctc_base','mini']
H={r['consult_uid']:r for r in tsv(NV2+'heldout600.tsv')}
cl={}
for l in open(F+'termmetrics-v2-20261206/rows_v2.jsonl'):
    r=json.loads(l)
    if r['kind']=='pos': cl.setdefault((r['uid'],r['term']),r['m_full'])
elig=[]
for l in open(F+'heldout-labels-20261205/merged_labels.jsonl'):
    r=json.loads(l)
    if r['consult_uid'] in H and r.get('complete') and not r.get('canary_hit') and r.get('train_use')=='positive' and r.get('t_sec') is not None and r.get('final_spoken')=='yes':
        elig.append(r)
elig.sort(key=lambda r:(r['consult_uid'],r['term'],r['t_sec']))
rng=random.Random(20261206); rng.shuffle(elig)
HL=F+'heldout-labels-20261205/'
ITEMS={}
for it in json.load(open(HL+'items_ho_reused.json'))['items']: ITEMS[it['consult_uid']]=it
for f in sorted(glob.glob(HL+'items_new_w*.jsonl')):
    for l in open(f):
        it=json.loads(l); ITEMS[it['consult_uid']]=it
def resolve(r):
    it=ITEMS.get(r['consult_uid']); t=r['t_sec']
    if not it or not it.get('tmap') or not it.get('windows'): return None
    c=None
    for cs,ce,os_ in it['tmap']:
        if os_<=t<=os_+(ce-cs): c=cs+(t-os_); break
    if c is None: return None
    for w in it['windows']:
        if w['cstart']<=c<w['cend']+0.01: return (w['uri'],c-w['cstart'])
    return None
sample=[];skipped=collections.Counter(); cache={}
for r in elig:
    if len(sample)>=150: break
    u=r['consult_uid']
    if u not in cache:
        cache[u]=(all(engine_path(e,u,H) for e in ENG),None)
    ok=cache[u][0]; ap=resolve(r) if ok else None
    if not ok: skipped['no_engine_tx']+=1; continue
    if not ap: skipped['no_audio']+=1; continue
    sample.append((r,ap))
status(f'partB {m} sample={len(sample)} skipped={dict(skipped)} (positive+spoken-yes pool={len(elig)})')
words={}
def win(e,u,t):
    k=(e,u)
    if k not in words: words[k]=load_words(e,u,H)
    return ' '.join(w[2] for w in words[k] if t-25<=w[0]<=t+10)

import urllib.request
def mgcall(P):
    body={'model':'medgemma2','messages':[{'role':'user','content':P}],'temperature':0,'max_tokens':600}
    for k in range(4):
        try:
            req=urllib.request.Request('http://localhost:18300/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            return json.load(urllib.request.urlopen(req,timeout=300))['choices'][0]['message']['content']
        except Exception as e: err=e; time.sleep(3)
    raise RuntimeError(repr(err))
def one(i):
    r,ap=sample[i]; u=r['consult_uid']; t=r['t_sec']; rr=random.Random(20261206*1000+i); order=ENG[:]; rr.shuffle(order)
    lab=dict(zip('ABCD',order)); 
    for lim in (300,150,60):
        tx={L:win(e,u,t)[:lim] for L,e in lab.items()}
        P=f"""TEXT-ONLY task (no audio). A clinical term was spoken in a doctor-patient consultation in India (English mixed with Indian languages). Target term: "{r['term']}" (type: {r['type']}). A human labeller heard it as: "{(r.get('heard_as') or '')[:100]}".
Four automatic transcripts (A-D) of the same excerpt follow. For each, say whether it contains the target term in ANY spelling or script (phonetic, transliterated, inflected forms count). An unrelated lookalike word does not count.
A: {tx['A']}
B: {tx['B']}
C: {tx['C']}
D: {tx['D']}
Do NOT explain or analyse. Your entire reply must be exactly one JSON object and nothing else: {{"A":"yes|no|unsure","B":"yes|no|unsure","C":"yes|no|unsure","D":"yes|no|unsure"}}"""
        try:
            txt=mgcall(P); mm=dict(re.findall(r'"?([ABCD])"?\s*[:=\-]\s*"?(yes|no|unsure)',txt,re.I)); assert len(mm)>=3, 'unparsed:'+repr(txt[:60]); v={e:mm.get(L,'').lower() for L,e in lab.items()}; break
        except Exception as ex: v={}; status(f'mg item {i} lim {lim} fail {ex!r}'[:200])
    return dict(i=i,uid=u,term=r['term'],type=r['type'],t_sec=t,labels=lab,audible='n/a',verdict=v,claude=cl.get((u,r['term'])))
t0=time.time()
with ThreadPoolExecutor(16) as ex: res=list(ex.map(one,range(len(sample))))
json.dump(dict(model='MedGemma 2 26B-A4B (TEXT-ONLY judgement from transcripts + labeller heard_as; NOT an audio check)',n=len(sample),skipped=dict(skipped),pool=len(elig),rows=res),open(W+'/partB_medgemma26b.json','w'))
status('partB medgemma done in %ds, scored %d'%(time.time()-t0,sum(1 for r in res if r['verdict'])))
