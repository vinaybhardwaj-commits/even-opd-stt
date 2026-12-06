"""Acceptance test for the rebuild: torch encoder+CTC vs ONNX on real audio. Prints max abs diff of logprobs and the greedy text of both."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import *; from model_ctc import *; from base_model import Base
import tempfile
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]
dev=sys.argv[1] if len(sys.argv)>1 else "cpu"
tmp=tempfile.mkdtemp(dir=W+"data")
M=load_base(dev).eval(); F=Feat(dev); K=Masks(dev); B=Base("cpu"); n=0
for i in idx:
    f=audio_file(i["audio"],tmp) if i.get("audio") else None
    if not f: continue
    segs=group(load_segments(i["saaras"]))
    if len(segs)<3: continue
    wav=read16k(f); g=segs[2]; x=wav[int(g["t0"]*16000):int(g["t1"]*16000)]
    with torch.no_grad():
        ft,fl=F([x]); lg,ol=M(ft,fl); lp=K.lang_logprobs(lg,[g["lang"]])[0,:int(ol[0])].cpu()
    lp_o,n_o=B.logprobs(x,g["lang"])
    T=min(lp.shape[0],lp_o.shape[0]); d=(lp[:T]-lp_o[:T]).abs().max().item()
    print(i["consult_uid"],g["lang"],"frames torch/onnx",lp.shape[0],lp_o.shape[0],"max|dlogp| %.4g"%d)
    print(" torch:",B.greedy(lp,g["lang"])[:100]); print(" onnx :",B.greedy(lp_o,g["lang"])[:100]); n+=1
    if n>=3: break
