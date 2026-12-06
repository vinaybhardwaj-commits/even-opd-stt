"""F1 negative control: the OLD behaviour (BatchNorm left in train mode on identity placeholders) must FAIL the train/eval logit check, the new one must pass. Proves the assert has teeth."""
import os,sys,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; import torch,soundfile as sf
from model_ctc import IndicCTC,Feat
dev="cpu"; m=IndicCTC(); m.load_state_dict(torch.load(W+"data/base/base_ctc.pt",map_location="cpu")); F=Feat(dev)
rows=[json.loads(l) for l in open(W+"data/train.jsonl")][:3]
wavs=[sf.read(r["path"],dtype="float32")[0] for r in rows]; ft,fl=F(wavs)
drops=[mm for mm in m.modules() if isinstance(mm,torch.nn.Dropout)]
for mm in drops: mm.p=0.0
with torch.no_grad():
    m.eval(); le,_=m(ft,fl)
    m.train(); lt,_=m(ft,fl); print("NEW (BN pinned eval): max|train-eval| %.3e"%(le-lt).abs().max().item(),flush=True)
    for mm in m.modules():
        if isinstance(mm,torch.nn.modules.batchnorm._BatchNorm): mm.train()      # the old behaviour
    lo,_=m(ft,fl); print("OLD (BN in train mode): max|train-eval| %.3e  argmax-equal %s"%((le-lo).abs().max().item(),bool((le.argmax(-1)==lo.argmax(-1)).all())),flush=True)
