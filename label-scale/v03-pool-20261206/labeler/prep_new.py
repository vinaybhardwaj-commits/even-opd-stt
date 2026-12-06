# usage: prep_new.py WORKER NWORKERS   (shards plan.json by index); appends one JSON line per consult to items_new_w<WORKER>.jsonl
import sys,os,json,subprocess,time,shutil
sys.path.insert(0,os.path.expanduser('~/oc/fable/v03-pool-20261206/labeler'))
from common import *
import numpy as np
W=int(sys.argv[1]); NW=int(sys.argv[2]); LIMIT=int(sys.argv[3]) if len(sys.argv)>3 else 10**9
PAD=0.25; GAP=2.0
import torch
torch.set_num_threads(2)
from silero_vad import load_silero_vad,get_speech_timestamps
VADM=load_silero_vad()
def decode(path):
    b=subprocess.run(['ffmpeg','-loglevel','error','-i',path,'-ac','1','-ar','16000','-f','s16le','-'],capture_output=True,timeout=900,check=True).stdout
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
CL=os.path.expanduser('~/eta-data/consult/clips/')
TMP=f'{OUT}/tmp_w{W}'; os.makedirs(TMP,exist_ok=True)
def fetch(e):
    a=e['audio']
    if a['kind']=='webm': return a['path'],False
    loc=CL+a['path']+'/consult.flac'
    if os.path.exists(loc): return loc,False
    dst=f'{TMP}/{e["id"]}.flac'
    cmd=f'source ~/oc/fable/stt17-20261202/r2audio.sh; rclone copyto "ea:eta-audio/{a["r2_prefix"]}/consult.flac" "{dst}" 2>&1 | tail -2'
    for k in range(3):
        r=subprocess.run(['bash','-c',cmd],capture_output=True,text=True,timeout=600)
        if os.path.exists(dst) and os.path.getsize(dst)>1000: return dst,True
        time.sleep(3)
    raise RuntimeError('r2 download failed '+r.stdout[-200:])
plan=json.load(open(OUT+'/plan_new.json'))
done=set(); fn=f'{OUT}/items_new_w{W}.jsonl'
import glob   # v0.3: shard count was raised 4 -> 8 mid-run; the done set is the union over all shard files
for _f in glob.glob(f'{OUT}/items_new_w*.jsonl'):
    for l in open(_f):
        try: done.add(json.loads(l)['id'])
        except Exception: pass
n=0
for idx,e in enumerate(plan):
    if idx%NW!=W or e['id'] in done or e.get('reused'): continue
    if n>=LIMIT: break
    iid=e['id']; t0=time.time()
    try:
        path,tmp=fetch(e); x=decode(path)
        if tmp: os.remove(path)
        segs,total=vad(x)
        parts=[];tmap=[];pos=0.0
        for s,e2 in segs:
            a=int(s*16000);b=int(e2*16000);parts.append(x[a:b]);tmap.append([pos,pos+(b-a)/16000,s]);pos+=(b-a)/16000
        cat=np.concatenate(parts) if parts else np.zeros(0,dtype=np.int16); cd=len(cat)/16000
        wl=[];files=[]
        if cd>=3.0:
            for i,(s,e2) in enumerate(windows(cd)):
                f=f'{TMP}/{iid}_w{i}.mp3'; enc(cat[int(s*16000):int(e2*16000)],f); files.append(f)
                wl.append(dict(cstart=s,cend=e2,uri=f'{BUCKET}/audio_v03/{iid}_w{i}.mp3'))
        if files:
            r=gc(['storage','cp']+files+[f'{BUCKET}/audio_v03/'])
            for f in files: os.remove(f)
            if r.returncode!=0: print('UPLOAD FAIL',iid,r.stderr[-300:],flush=True); continue
        item=dict(id=iid,consult_uid=e['consult_uid'],source=e['source'],day=e['audio']['ist_date'],audio_s=total,speech_s=cd,tmap=tmap,terms=e['terms'],windows=wl)
        with open(fn,'a') as f: f.write(json.dumps(item)+'\n')
        n+=1; print(iid,round(total),'->',round(cd),'s',len(wl),'win %.0fs'%(time.time()-t0),flush=True)
    except Exception as ex:
        print('FAIL',iid,repr(ex)[:200],flush=True)
