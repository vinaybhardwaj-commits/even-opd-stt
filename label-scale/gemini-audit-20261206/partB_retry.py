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
def cut(ap,t):
    uri,off=ap; s0=max(0,off-25); d=off+10-s0
    a=subprocess.run(['gsutil','cat',uri],env=ENV,capture_output=True,timeout=300,check=True).stdout
    return subprocess.run(['nice','-n','10','ffmpeg','-loglevel','error','-ss',str(s0),'-t',str(d),'-i','pipe:0','-ac','1','-ar','16000','-codec:a','libmp3lame','-b:a','32k','-f','mp3','-'],input=a,capture_output=True,timeout=300,check=True).stdout
def one(i):
    r,ap=sample[i]; u=r['consult_uid']; t=r['t_sec']; rr=random.Random(20261206*1000+i); order=ENG[:]; rr.shuffle(order)
    lab=dict(zip('ABCD',order)); tx={L:win(e,u,t) for L,e in lab.items()}
    P=f"""The audio is a 35-second excerpt of a doctor-patient consultation in an Indian hospital (English mixed with Hindi/Kannada/Telugu/Tamil etc.). The target clinical term is: "{r['term']}" (type: {r['type']}). It is believed to be spoken near the 25-second mark of the clip.
Below are four candidate automatic transcripts (A-D) of the same excerpt from different speech engines; they may contain errors or be empty.
Task: (1) decide whether the target term is actually audible in the audio. (2) For each transcript decide whether it correctly contains the spoken term in ANY spelling or script (Latin, Devanagari, Kannada, etc., phonetic or transliterated spellings, inflected forms count) at roughly the right position. Judge against the audio; a transcript that contains an unrelated lookalike word does not count.
Transcript A: {tx['A']}
Transcript B: {tx['B']}
Transcript C: {tx['C']}
Transcript D: {tx['D']}
Answer with ONLY one JSON object, no prose, no quotes of the transcripts: {{"term_audible":"yes|no|unsure","A":"yes|no|unsure","B":"yes|no|unsure","C":"yes|no|unsure","D":"yes|no|unsure"}}"""
    try:
        a=cut(ap,t); txt=call(model,[{'inlineData':{'mimeType':'audio/mp3','data':base64.b64encode(a).decode()}},{'text':P}],maxout=8192,tag=f'B_{m}')
        j=json.loads(txt[txt.find('{'):txt.rfind('}')+1]); v={e:str(j.get(L,'')).lower() for L,e in lab.items()}; aud=str(j.get('term_audible','')).lower()
    except Exception as ex: v={};aud='';status(f'partB {m} item {i} fail {ex!r}'[:200])
    return dict(i=i,uid=u,term=r['term'],type=r['type'],t_sec=t,labels=lab,audible=aud,verdict=v,claude=cl.get((u,r['term'])))
with ThreadPoolExecutor(6) as ex: res=[one(148)]
json.dump(dict(model=model,n=len(sample),skipped=dict(skipped),pool=len(elig),rows=res),open(W+f'/partB_{m}_retry.json','w'))
status(f'partB {m} retry done ok={bool(res[0]["verdict"])}')
