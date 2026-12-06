"""GPU node. v0.2 decode of the IndicConformer-routed segments of the held-out consults (same segments/manifest as v0.1) with the fine-tuned encoder, two engines:
 ctc  -> engine "v02_ctc"  (CTC head, greedy)      rnnt -> engine "v02_rnnt" (RNNT heads, greedy, <=10 symbols/frame as the live HF code)
Non-IndicConformer segments are copied unchanged from the Mini transcript. Output DIR/<mode>/<uid>.json in mini_tx schema.
usage: decode_v02.py --enc work/winner.pt --heads work/rnnt_best.pt --mode ctc|rnnt|both --out DIR --audio data/decode_audio --segs data/decode_segs.jsonl"""
import os,sys,json,argparse,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np,torch,soundfile as sf
from model_ctc import IndicCTC,Feat,Masks
from model_rnnt import load_base_heads
from tok import Tok
ap=argparse.ArgumentParser(); ap.add_argument("--enc",required=True); ap.add_argument("--heads",default=None); ap.add_argument("--mode",default="both"); ap.add_argument("--out",required=True)
ap.add_argument("--audio",required=True); ap.add_argument("--segs",required=True); ap.add_argument("--limit",type=int,default=0)
a=ap.parse_args(); dev=os.environ.get("DEV","cuda")
m=IndicCTC(); sd=torch.load(a.enc,map_location="cpu"); m.load_state_dict(sd.get("model",sd)); m.to(dev).eval(); F=Feat(dev); K=Masks(dev); vocab=K.vocab; toks={l:Tok(l,vocab) for l in LANGS}
modes=["ctc","rnnt"] if a.mode=="both" else [a.mode]
if "rnnt" in modes: assert a.heads and os.path.exists(a.heads),"--heads missing: refusing to fall back to base heads"; H=load_base_heads(dev,a.heads).eval()   # languages come from the saved state dict (the GPU node has no ONNX post nets)
ENG={"ctc":"v02_ctc","rnnt":"v02_rnnt"}
for md in modes: os.makedirs("%s/%s"%(a.out,md),exist_ok=True)
rows=[json.loads(l) for l in open(a.segs)]
if a.limit: rows=rows[:a.limit]
t0=time.time(); n=0
for r in rows:
    uid=r["uid"]
    if all(os.path.exists("%s/%s/%s.json"%(a.out,md,uid)) for md in modes): continue
    segs=r["segments"]; res={md:[dict(s) for s in segs] for md in modes}
    for i in r["ic_idx"]:
        s=segs[i]; l=s["lang"]; p="%s/%s/%d.flac"%(a.audio,uid,i)
        if not os.path.exists(p): continue
        x=sf.read(p,dtype="float32")[0]
        with torch.no_grad():
            ft,fl=F([x])
            with torch.autocast("cuda" if dev=="cuda" else "cpu",dtype=torch.bfloat16,enabled=(dev=="cuda")):
                o,ol=m.encoder(audio_signal=ft,length=fl); lg=m.head(o.transpose(1,2))
            for md in modes:
                if md=="ctc":
                    lp=K.lang_logprobs(lg.float(),[l])[0,:int(ol[0])]; u=torch.unique_consecutive(lp.argmax(-1)).tolist(); txt=toks[l].decode([q for q in u if q!=256])
                else:
                    hy=H.greedy(o.transpose(1,2).float(),ol,[l])[0]; txt=toks[l].decode(hy)
                res[md][i]["text"]=txt; res[md][i]["engine"]="indicconformer-ft-v02-"+md
    for md in modes: json.dump({"consult_uid":uid,"engine":ENG[md],"audio_sec":r.get("audio_sec"),"status":"ok","segments":res[md]},open("%s/%s/%s.json"%(a.out,md,uid),"w"),ensure_ascii=False)
    n+=1
    if n%20==0: print("decoded",n,"consults %.0fs"%(time.time()-t0),flush=True)
print("DECODE_DONE",n,flush=True)
