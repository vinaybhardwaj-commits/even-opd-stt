import os,sys,json,tempfile
S=os.path.expanduser("~/oc/fable/sttft-20261205/scripts"); sys.path.insert(0,S)
from common import *; from seglib import *; from model_ctc import *; from base_model import Base; from tok import Tok
R=os.path.expanduser("~/oc/fable/refute-sttft-20261205/")
torch.set_num_threads(4)
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]
M=load_base("cpu").eval(); F=Feat("cpu"); K=Masks("cpu"); B=Base("cpu"); n=0; out=[]
bn=[m for m in M.modules() if isinstance(m,torch.nn.BatchNorm1d)]
for i in idx[5:]:
    f=audio_file(i["audio"],R+"tmp") if i.get("audio") else None
    if not f: continue
    segs=group(load_segments(i["saaras"]))
    if len(segs)<6: continue
    wav=read16k(f); g=segs[5]; x=wav[int(g["t0"]*16000):int(g["t1"]*16000)]
    with torch.no_grad():
        ft,fl=F([x]); M.eval(); lg,ol=M(ft,fl); lp=K.lang_logprobs(lg,[g["lang"]])[0,:int(ol[0])]
        # train-mode BN only (dropout off): batch stats instead of running stats
        for b in bn: b.train(); b.momentum=0.0
        lg2,_=M(ft,fl); lp2=K.lang_logprobs(lg2,[g["lang"]])[0,:int(ol[0])]
        for b in bn: b.eval()
    lp_o,n_o=B.logprobs(x,g["lang"]); T=min(lp.shape[0],lp_o.shape[0])
    gt=B.greedy(lp,g["lang"]); g2=B.greedy(lp2,g["lang"])
    ids=[k for k in torch.unique_consecutive(lp.argmax(-1)).tolist() if k!=256]
    re_ids=Tok(g["lang"],K.vocab).encode(gt)
    print("clip",n,g["lang"],"dur %.1f"%(g["t1"]-g["t0"]),"frames",lp.shape[0],lp_o.shape[0],"max|dlogp| torch-vs-onnx %.3g"%(lp[:T]-lp_o[:T]).abs().max().item(),
      "| eval-vs-trainBN max|dlogp| %.3g"%(lp-lp2).abs().max().item(),"| greedy same(torch,onnx)",gt==B.greedy(lp_o,g["lang"]),"| trainBN greedy same",gt==g2,
      "| model ids==Tok.encode(text)",ids==re_ids,len(ids),len(re_ids))
    n+=1
    if n>=3: break
