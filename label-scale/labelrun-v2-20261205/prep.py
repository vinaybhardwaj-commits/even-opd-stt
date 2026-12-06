# usage: python -B prep.py pilot|full   -> items_<set>.json, uploads VAD-trimmed mp3 windows, deletes local mp3s
import sys,os,json,random,subprocess,glob
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-v2-20261205'))
from common import *
import numpy as np
import lib
from lib import *
SET=sys.argv[1]; SEED=20261204
PAD=0.25; GAP=2.0
import torch
torch.set_num_threads(4)
from silero_vad import load_silero_vad,get_speech_timestamps
VADM=load_silero_vad()
def dur(path): return float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',path],text=True,timeout=120).strip())
def decode(path):
    b=subprocess.run(['ffmpeg','-loglevel','error','-i',path,'-ac','1','-ar','16000','-f','s16le','-'],capture_output=True,timeout=600,check=True).stdout
    return np.frombuffer(b,dtype=np.int16)
def vad(x):
    w=torch.from_numpy(x.astype(np.float32)/32768.0)
    ts=get_speech_timestamps(w,VADM,sampling_rate=16000,return_seconds=True,min_speech_duration_ms=250,min_silence_duration_ms=100)
    segs=[]
    for t in ts:
        if segs and t['start']-segs[-1][1]<=GAP: segs[-1][1]=t['end']
        else: segs.append([t['start'],t['end']])
    total=len(x)/16000; pad=[]
    for s,e in segs:
        s=max(0,s-PAD); e=min(total,e+PAD)
        if pad and s<=pad[-1][1]: pad[-1][1]=max(pad[-1][1],e)
        else: pad.append([s,e])
    return pad,total
def windows(d):
    w=[];s=0.0
    while True:
        e=min(s+600.0,d); w.append((s,e))
        if e>=d-0.01: break
        s+=585.0
    return w
def enc(x,dst):
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar','16000','-ac','1','-i','-','-codec:a','libmp3lame','-b:a','32k',dst],input=x.tobytes(),check=True,timeout=280)
def make_decoys(cu,c,pool):
    r2=random.Random(f'{SEED}-{cu}'); own=c['terms']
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
        if fuzzy_in(c['ttxt'],t['aliases']+[t['term'].lower()]): return False
        return True
    for typ in quota+['any']*5:
        for _,t in cand:
            if len(dec)>=5: break
            if typ!='any' and t['type']!=typ: continue
            if ok(t):
                dec.append(dict(term=t['term'],type=t['type'],aliases=t['aliases'],signed=False,sources=['decoy'],role='decoy')); used.add(norm(t['term'])); break
    assert len(dec)==5,(cu,len(dec))
    terms=[dict(term=t['term'],type=t['type'],aliases=t['aliases'],signed=t['signed'],sources=t['sources'],role='signed' if t['signed'] else 'draft') for t in own]+dec
    r2.shuffle(terms); return terms
allc=lib.build_all()
pool=[(cu,t) for cu,c in allc.items() for t in c['terms']]; pool.sort(key=lambda x:(x[0],x[1]['term']))
S=json.load(open(os.path.expanduser('~/oc/fable/labelbake-20261204/sample.json')))
pilot={i['consult_uid']:i for i in S['items'] if i['kind']=='consult'}
elig=[];skipped={'short':0,'nodrug':0,'noaudio':0}
for cu in sorted(allc):
    c=allc[cu]
    if c['n_signed']==0: skipped['nodrug']+=1; continue
    p=R+c['day']+'/'+c['stem']+'.webm'
    if not os.path.exists(p): skipped['noaudio']+=1; continue
    c['dur']=dur(p)
    if c['dur']<120: skipped['short']+=1; continue
    elig.append(cu)
print('eligible',len(elig),skipped,flush=True)
if SET=='pilot': todo=[(i['id'],cu) for cu,i in pilot.items()]
else: todo=[(f'f{k+1:03d}',cu) for k,cu in enumerate(elig) if cu not in pilot]
# sanity: rebuilt decoys equal bake-off decoys for pilot consults
if SET=='pilot':
    bad=0
    for iid,cu in todo:
        t=make_decoys(cu,allc[cu],pool); a={x['term'] for x in t}; b={x['term'] for x in pilot[cu]['terms']}
        bad+= (a!=b)
    print('decoy/term rebuild mismatches vs bake-off sample:',bad,'of',len(todo),flush=True)
items=[]
tmpd=OUT+'/audio'
os.makedirs(tmpd,exist_ok=True)
for iid,cu in todo:
    c=allc[cu]; path=R+c['day']+'/'+c['stem']+'.webm'
    terms=pilot[cu]['terms'] if SET=='pilot' else make_decoys(cu,c,pool)
    x=decode(path); segs,total=vad(x)
    parts=[];tmap=[];pos=0.0
    for s,e in segs:
        a=int(s*16000);b=int(e*16000);parts.append(x[a:b]);tmap.append([pos,pos+(b-a)/16000,s]);pos+=(b-a)/16000
    cat=np.concatenate(parts) if parts else np.zeros(0,dtype=np.int16)
    cd=len(cat)/16000
    wl=[]; files=[]
    if cd>=3.0:
        for i,(s,e) in enumerate(windows(cd)):
            f=f'{tmpd}/{iid}_w{i}.mp3'; enc(cat[int(s*16000):int(e*16000)],f); files.append(f)
            wl.append(dict(cstart=s,cend=e,uri=f'{BUCKET}/audio/{iid}_w{i}.mp3'))
    if files:
        r=gc(['storage','cp']+files+[f'{BUCKET}/audio/'])
        if r.returncode!=0: print('UPLOAD FAIL',iid,r.stderr[-300:]); sys.exit(1)
        for f in files: os.remove(f)
    items.append(dict(id=iid,consult_uid=cu,day=c['day'],audio_s=total,speech_s=cd,tmap=tmap,terms=terms,windows=wl))
    print(iid,round(total),'->',round(cd),'s kept',len(wl),'win',flush=True)
    json.dump(dict(set=SET,eligible=len(elig),skipped=skipped,items=items),open(f'{OUT}/items_{SET}.json','w'))
tot=sum(i['audio_s'] for i in items);kept=sum(i['speech_s'] for i in items)
print('VAD removed %.1f%% of audio (%d consults, %.0f min -> %.0f min)'%(100*(1-kept/tot),len(items),tot/60,kept/60))
