"""Public speech for the ~20% forgetting guard: ai4bharat/IndicVoices (CC-BY-4.0, research use OK; gated=auto, access via V's HF account token in ~/.claude/secrets/hf_token).
~HOURS per language (kn, hi, te), utterances 1-20 s, text = 'text' field cleaned like the consult targets (punctuation out, digit rows dropped, Latin rows dropped).
Writes data/public_audio/<lang>/*.flac and data/public.jsonl. If the dataset is not reachable the manifest is not written and the reason goes to logs/public_data.log (train then runs without the mix)."""
import os,sys,io,json,re,unicodedata; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np,soundfile as sf
LOG=W+"logs/public_data.log"; HOURS=float(os.environ.get("PUB_HOURS","14"))
NAME={"kn":"kannada","hi":"hindi","te":"telugu"}; RNG={"kn":(0x0C80,0x0CFF),"hi":(0x0900,0x097F),"te":(0x0C00,0x0C7F)}
def clean(t,l):
    lo,hi=RNG[l]; o=[]
    for ch in t:
        c=unicodedata.category(ch)
        if c[0] in "LM":
            if not (lo<=ord(ch)<=hi): return None
            o.append(ch)
        elif c[0]=="N": return None
        elif ch in "‌‍": pass
        else: o.append(" ")
    return re.sub(r"\s+"," ","".join(o)).strip()
try:
    tok=open(os.path.expanduser("~/.claude/secrets/hf_token")).read().strip()
    from huggingface_hub import hf_hub_download,HfApi
    import pyarrow.parquet as pq
    files=HfApi(token=tok).list_repo_files("ai4bharat/IndicVoices",repo_type="dataset")
except Exception as e:
    log("PUBLIC DATA SKIPPED: "+str(e)[:200],LOG); sys.exit(0)
def fleurs():
    """fallback when IndicVoices access is not granted: google/fleurs (CC-BY-4.0, ungated), train split"""
    import tarfile,librosa
    out=open(W+"data/public.jsonl","w"); tot={}
    for l,code in (("kn","kn_in"),("hi","hi_in"),("te","te_in")):
        os.makedirs(W+"data/public_audio/"+l,exist_ok=True)
        tsv_p=hf_hub_download("google/fleurs","data/%s/train.tsv"%code,repo_type="dataset",token=tok,cache_dir=W+"data/hf_cache")
        txt={}
        for ln in open(tsv_p,encoding="utf8"):
            f=ln.rstrip("\n").split("\t")
            if len(f)>3: txt[f[1]]=f[2]
        tar=hf_hub_download("google/fleurs","data/%s/audio/train.tar.gz"%code,repo_type="dataset",token=tok,cache_dir=W+"data/hf_cache")
        n=0;sec=0.0
        with tarfile.open(tar) as T:
            for m in T:
                if not m.name.endswith(".wav"): continue
                fn=os.path.basename(m.name); t=clean(txt.get(fn,""),l)
                if not t or len(t)<3: continue
                x,sr=sf.read(io.BytesIO(T.extractfile(m).read()),dtype="float32")
                if x.ndim>1: x=x.mean(1)
                if sr!=16000: x=librosa.resample(x,orig_sr=sr,target_sr=16000)
                d=len(x)/16000
                if not(1.0<=d<=20.0): continue
                pth="%sdata/public_audio/%s/%s_%05d.flac"%(W,l,l,n); sf.write(pth,x,16000,format="FLAC")
                out.write(json.dumps({"id":"pub_%s_%05d"%(l,n),"uid":"public","lang":l,"dur":round(d,2),"text":t,"path":pth},ensure_ascii=False)+"\n"); n+=1; sec+=d
        os.remove(tar); tot[l]=(n,round(sec/3600,1)); log("public(FLEURS) %s: %d utts %.1f h"%(l,n,sec/3600),LOG)
    out.close(); log("PUBLIC_DONE FLEURS "+json.dumps(tot),LOG); sys.exit(0)
try:
    hf_hub_download("ai4bharat/IndicVoices","kannada/train-00000-of-00088.parquet",repo_type="dataset",token=tok,cache_dir=W+"data/hf_cache"); gated=False
except Exception as e:
    log("IndicVoices not accessible with the lab HF token (gated, access not granted): "+str(e)[:120].replace("\n"," ")+" -> using FLEURS (CC-BY-4.0) instead",LOG); gated=True
if gated: fleurs()
out=open(W+"data/public.jsonl","w"); tot={}
for l,nm in NAME.items():
    os.makedirs(W+"data/public_audio/"+l,exist_ok=True); sec=0.0;n=0
    for fn in sorted(f for f in files if f.startswith(nm+"/train-")):
        if sec>=HOURS*3600: break
        p=hf_hub_download("ai4bharat/IndicVoices",fn,repo_type="dataset",token=tok,cache_dir=W+"data/hf_cache")
        t=pq.read_table(p); cols=t.column_names
        for r in t.to_pylist():
            if sec>=HOURS*3600: break
            d=r.get("duration") or 0
            if not (1.0<=d<=20.0): continue
            txt=clean(r.get("text") or r.get("verbatim") or "",l)
            if not txt or len(txt)<3: continue
            a=r["audio_filepath"]; 
            try: x,sr=sf.read(io.BytesIO(a["bytes"]),dtype="float32")
            except Exception: continue
            if x.ndim>1: x=x.mean(1)
            if sr!=16000:
                import librosa; x=librosa.resample(x,orig_sr=sr,target_sr=16000)
            pth="%sdata/public_audio/%s/%s_%05d.flac"%(W,l,l,n); sf.write(pth,x,16000,format="FLAC")
            out.write(json.dumps({"id":"pub_%s_%05d"%(l,n),"uid":"public","lang":l,"dur":round(len(x)/16000,2),"text":txt,"path":pth},ensure_ascii=False)+"\n"); n+=1; sec+=len(x)/16000
        os.remove(p)
    tot[l]=(n,round(sec/3600,1)); log("public %s: %d utts %.1f h"%(l,n,sec/3600),LOG)
out.close(); log("PUBLIC_DONE "+json.dumps(tot),LOG)
