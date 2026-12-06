"""v0.2 D3: split Saaras segments longer than 20 s. No word timestamps exist, so: k = ceil(dur/16.5) pieces; each interior cut is placed at the lowest-energy point (0.25 s smoothed RMS) within +-2.0 s of the equal-time position,
and the words are divided at the word boundary whose cumulative-character fraction is closest to the cut's time fraction. Pieces must be 3..19.5 s. Mis-split pieces are removed later by the alignment gate (NLL / CER against the base model).
Writes data/segs_split.json {uid: [{t0,t1,lang,pieces:[{t0,t1,text}]}]}.  usage: v3_long_split.py K N   (shard k of n)   |  v3_long_split.py merge"""
import os,sys,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import load_segments,audio_file,read16k
from v3_audio import audio_of
import numpy as np
LOG=W+"logs/long_split.log"
def pieces(seg,wav):
    d=seg["t1"]-seg["t0"]; k=max(2,math.ceil(d/16.5)); words=seg["text"].split()
    if len(words)<2*k: return None
    x=wav[int(seg["t0"]*16000):int(seg["t1"]*16000)]
    if len(x)<16000*d*0.9: return None
    hop=160; n=len(x)//hop; e=np.sqrt(np.convolve(x[:n*hop].reshape(n,hop)**2,np.ones(1))[:,:].mean(1)) if False else np.sqrt((x[:n*hop].reshape(n,hop)**2).mean(1))
    w=25; es=np.convolve(e,np.ones(w)/w,mode="same")
    cuts=[0.0]
    for j in range(1,k):
        T=d*j/k; lo=max(cuts[-1]+3.0,T-2.0); hi=min(d-3.0*(k-j),T+2.0)
        if hi<=lo: return None
        a,b=int(lo*100),int(hi*100); i=a+int(np.argmin(es[a:b])); cuts.append(i/100.0)
    cuts.append(d)
    if any(cuts[i+1]-cuts[i]<3.0 or cuts[i+1]-cuts[i]>19.5 for i in range(k)): return None
    cs=np.cumsum([len(w_)+1 for w_ in words]); tot=cs[-1]; wi=[0]
    for j in range(1,k):
        f=cuts[j]/d; idx=int(np.argmin(np.abs(cs/tot-f)))+1; idx=max(idx,wi[-1]+1); wi.append(min(idx,len(words)-(k-j)))
    wi.append(len(words))
    if any(wi[i+1]-wi[i]<1 for i in range(k)): return None
    return [{"t0":round(seg["t0"]+cuts[i],2),"t1":round(seg["t0"]+cuts[i+1],2),"text":" ".join(words[wi[i]:wi[i+1]])} for i in range(k)]
if len(sys.argv)>1 and sys.argv[1]=="merge":
    out={}
    for f in sorted(glob.glob(W+"data/segs_split_*.json")): out.update(json.load(open(f)))
    json.dump(out,open(W+"data/segs_split.json","w"),ensure_ascii=False); n=sum(len(v) for v in out.values())
    log("SPLIT_MERGED consults %d long segments split %d"%(len(out),n),LOG); sys.exit(0)
k,n=int(sys.argv[1]),int(sys.argv[2])
U=json.load(open(W+"data/universe.json")); res={}; tmp=W+"data/tmp_split_%d"%k; os.makedirs(tmp,exist_ok=True); stat=collections.Counter() if False else __import__("collections").Counter()
todo=[]
for uid in sorted(U):
    try: segs=load_segments(U[uid]["saaras"],retag=True)
    except Exception: continue
    L_=[s for s in segs if s["lang"] in LANGS and s["t1"]-s["t0"]>20.0]
    if L_: todo.append((uid,L_))
todo=todo[k::n]; log("shard %d/%d: %d consults with long segments"%(k,n,len(todo)),LOG)
for i,(uid,L_) in enumerate(todo):
    a,_s=audio_of(uid); f=audio_file(a,tmp) if a else None
    if not f: stat["no_audio"]+=1; continue
    wav=read16k(f); out=[]
    for s in L_:
        p=pieces(s,wav)
        if p: out.append({"t0":round(s["t0"],2),"t1":round(s["t1"],2),"lang":s["lang"],"pieces":p}); stat["split"]+=1
        else: stat["unsplittable"]+=1
    if out: res[uid]=out
    if f.startswith(tmp): os.remove(f)
    if (i+1)%20==0: log("shard %d: %d/%d %s"%(k,i+1,len(todo),dict(stat)),LOG)
json.dump(res,open(W+"data/segs_split_%d.json"%k,"w"),ensure_ascii=False)
log("LONG_SPLIT_SHARD_DONE %d %s"%(k,dict(stat)),LOG)
