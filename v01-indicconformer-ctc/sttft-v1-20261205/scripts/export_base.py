"""One-off (t4 CPU): ONNX assets -> torch state dict data/base/base_ctc.pt (+ vocab.json, language_masks.json) to ship to the GPU node."""
import os,sys,shutil; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from model_ctc import *
os.makedirs(W+"data/base",exist_ok=True)
m=load_base("cpu"); torch.save(m.state_dict(),W+"data/base/base_ctc.pt")
for f in ("vocab.json","language_masks.json"): shutil.copy(HF_SNAP+"/assets/"+f,W+"data/base/"+f)
print("EXPORTED",os.path.getsize(W+"data/base/base_ctc.pt"))
