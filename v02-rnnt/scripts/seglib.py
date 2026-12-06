import os,sys,json,re,subprocess,tempfile
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
R2SH=os.path.expanduser("~/oc/fable/stt17-20261202/r2audio.sh")
CL=os.path.expanduser("~/eta-data/consult/clips/")
def audio_file(a,tmpdir):
    """local consult.flac, else R2 copy (read only). returns path or None"""
    if a["kind"]=="webm": return a["path"] if os.path.exists(a["path"]) else None
    loc=CL+a["path"]+"/consult.flac"
    if os.path.exists(loc): return loc
    dst=os.path.join(tmpdir,a["path"].replace("/","_")+".flac")
    if not os.path.exists(dst):
        subprocess.run(["bash","-c",'source %s; rclone copyto "ea:eta-audio/%s/consult.flac" "%s" 2>&1 | tail -2'%(R2SH,a["r2_prefix"],dst)],capture_output=True,text=True,timeout=280)
    return dst if os.path.exists(dst) and os.path.getsize(dst)>1000 else None
def read16k(path):
    """decode to 16 kHz mono float32 via ffmpeg"""
    p=subprocess.run(["ffmpeg","-v","error","-i",path,"-ac","1","-ar","16000","-f","f32le","-"],capture_output=True,timeout=280)
    return np.frombuffer(p.stdout,dtype=np.float32)
def _script_lang(txt):
    """segments Saaras tagged en-IN (or other) whose text is in Kannada/Devanagari/Telugu script are Indic speech: retag by dominant script"""
    c={"kn":len(re.findall(r"[\u0c80-\u0cff]",txt)),"hi":len(re.findall(r"[\u0900-\u097f]",txt)),"te":len(re.findall(r"[\u0c00-\u0c7f]",txt))}; lat=len(re.findall(r"[A-Za-z]",txt)); tot=sum(c.values())
    if tot==0 or tot<=lat: return None
    k=max(c,key=c.get); return k if c[k]>=0.8*tot else None
def load_segments(path,retag=False):
    t=json.load(open(path)); out=[]
    for s in t["segments"]:
        ex=s.get("extras",{}); t0=ex.get("clip_t0_s"); t1=ex.get("clip_t1_s")
        txt=re.sub(r"\s+"," ",(s.get("text") or "")).strip()
        if t0 is None or t1 is None or not txt: continue
        lg=lang2(s.get("lang"))
        if retag and lg not in LANGS:
            r_=_script_lang(txt)
            if r_: lg=r_
        out.append({"t0":float(t0),"t1":float(t1),"text":txt,"lang":lg,"spk":s.get("speaker")})
    out.sort(key=lambda x:x["t0"]); return out
def group(segs,maxlen=20.0,maxgap=1.0,minlen=1.0):
    """merge consecutive same-language Saaras segments into <=maxlen s utterances (cuts only on Saaras boundaries)"""
    out=[];cur=None
    for s in segs:
        if s["lang"] not in LANGS: 
            if cur: out.append(cur); cur=None
            continue
        if cur and s["lang"]==cur["lang"] and s["t0"]-cur["t1"]<=maxgap and s["t1"]-cur["t0"]<=maxlen:
            cur["t1"]=max(cur["t1"],s["t1"]); cur["text"]+=" "+s["text"]; cur["n"]+=1
        else:
            if cur: out.append(cur)
            cur=dict(s); cur["n"]=1
    if cur: out.append(cur)
    return [g for g in out if g["t1"]-g["t0"]>=minlen and g["t1"]-g["t0"]<=maxlen+8]   # a single long Saaras segment is kept up to 28 s then dropped later

def apply_override(segs,ops):
    """v2: ops = [{k0,k1,mode:'replace',text,lang,t0,t1} | {k0,k1,mode:'splice',segs:[text per segment]}] on the retagged Saaras segment list"""
    ops=sorted(ops,key=lambda o:o["k0"]); out=[]; k=0; oi=0
    while k<len(segs):
        if oi<len(ops) and ops[oi]["k0"]==k:
            o=ops[oi]; oi+=1
            if o["mode"]=="replace": out.append({"t0":o["t0"],"t1":o["t1"],"text":o["text"],"lang":o["lang"],"spk":segs[k]["spk"],"v2":"replace"})
            else:
                for j,kk in enumerate(range(o["k0"],o["k1"]+1)): x=dict(segs[kk]); x["text"]=o["segs"][j]; x["v2"]="splice"; out.append(x)
            k=o["k1"]+1
        else: out.append(segs[k]); k+=1
    return out

def apply_long_split(segs,spl,maxlen=20.0):
    """v0.2: replace Saaras segments longer than maxlen by their energy-split pieces (data/segs_split.json, built by v3_long_split.py); matched by rounded (t0,t1)"""
    if not spl: return segs
    m={(o["t0"],o["t1"]):o for o in spl}; out=[]
    for s in segs:
        o=m.get((round(s["t0"],2),round(s["t1"],2)))
        if o and not s.get("v2") and s["t1"]-s["t0"]>maxlen and s["lang"]==o["lang"]:
            for p in o["pieces"]: x=dict(s); x["t0"]=p["t0"]; x["t1"]=p["t1"]; x["text"]=p["text"]; x["v3split"]=True; out.append(x)
        else: out.append(s)
    return out
