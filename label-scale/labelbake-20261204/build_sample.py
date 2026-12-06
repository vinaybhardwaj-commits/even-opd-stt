import os,sys,json,random,subprocess
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelbake-20261204'))
from lib import *
SEED=20261204
os.makedirs(BASE+'/audio',exist_ok=True)
allc=build_all()
def dur(path):
    return float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',path],text=True,timeout=120).strip())
elig=[];skipped={'short':0,'nodrug':0,'noaudio':0}
for cu in sorted(allc):
    c=allc[cu]
    if c['n_signed']==0: skipped['nodrug']+=1; continue
    if not os.path.exists(R+c['day']+'/'+c['stem']+'.webm'): skipped['noaudio']+=1; continue
    c['dur']=dur(R+c['day']+'/'+c['stem']+'.webm')
    if c['dur']<120: skipped['short']+=1; continue
    elig.append(cu)
print('eligible',len(elig),skipped,flush=True)
rng=random.Random(SEED)
picks=rng.sample(elig,30)
pool=[]
for cu,c in allc.items():
    for t in c['terms']: pool.append((cu,t))
pool.sort(key=lambda x:(x[0],x[1]['term']))
def windows(d):
    w=[];s=0.0
    while True:
        e=min(s+600.0,d); w.append((s,e))
        if e>=d-0.01: break
        s+=585.0
    return w
def cut(src,s,e,dst):
    subprocess.run(['ffmpeg','-y','-loglevel','error','-ss',f'{s:.3f}','-t',f'{e-s:.3f}','-i',src,'-ac','1','-ar','16000','-codec:a','libmp3lame','-b:a','32k',dst],check=True,timeout=280)
items=[]
for k,cu in enumerate(picks):
    c=allc[cu]; r2=random.Random(f'{SEED}-{cu}')
    own=c['terms']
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
    r2.shuffle(terms)
    ws=windows(c['dur']); wl=[]
    for i,(s,e) in enumerate(ws):
        f=f'audio/c{k+1:02d}_w{i}.mp3'; cut(R+c['day']+'/'+c['stem']+'.webm',s,e,BASE+'/'+f); wl.append(dict(start=s,end=e,file=f))
    items.append(dict(id=f'c{k+1:02d}',kind='consult',consult_uid=cu,day=c['day'],stem=c['stem'],dur=c['dur'],tr_dur=c['tr_dur'],terms=terms,windows=wl))
    print(items[-1]['id'],cu,round(c['dur']),len(own),'own',len(ws),'win',flush=True)
# controls
rc=random.Random(SEED+1)
ctl={'tone':'sine=frequency=440:duration=60','silence':'anullsrc=r=16000:cl=mono','noise':'anoisesrc=color=white:amplitude=0.02:duration=60:sample_rate=16000'}
for nm,src in ctl.items():
    f=f'audio/ctl_{nm}_w0.mp3'
    cmd=['ffmpeg','-y','-loglevel','error','-f','lavfi','-i',src,'-t','60','-ac','1','-ar','16000','-codec:a','libmp3lame','-b:a','32k',BASE+'/'+f]
    subprocess.run(cmd,check=True,timeout=120)
    sel=[];seen=set()
    cp=pool[:]; rc.shuffle(cp)
    for _,t in cp:
        if norm(t['term']) in seen or len(t['term'])<4: continue
        seen.add(norm(t['term'])); sel.append(dict(term=t['term'],type=t['type'],aliases=t['aliases'],signed=False,sources=['control'],role='control'))
        if len(sel)==12: break
    items.append(dict(id=f'ctl_{nm}',kind='control',consult_uid=None,day=None,stem=None,dur=60.0,tr_dur=None,terms=sel,windows=[dict(start=0.0,end=60.0,file=f)]))
json.dump(dict(seed=SEED,eligible=len(elig),skipped=skipped,items=items),open(BASE+'/sample.json','w'),indent=1)
print('done',len(items))
