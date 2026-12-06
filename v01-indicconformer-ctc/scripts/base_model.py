"""Base IndicConformer-600M (HF ONNX/TS) wrapper for CTC log-probs, logs, base decode. CPU or GPU."""
import os,sys,json,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np,torch
class Base:
    def __init__(self,device="cpu"):
        import onnxruntime as ort
        a=HF_SNAP+"/assets/"; self.d=torch.device(device)
        self.pre=torch.jit.load(a+"preprocessor.ts",map_location=self.d)
        prov=["CUDAExecutionProvider","CPUExecutionProvider"] if device!="cpu" else ["CPUExecutionProvider"]
        so=ort.SessionOptions(); so.intra_op_num_threads=int(os.environ.get("ORT_THREADS","4"))
        self.enc=ort.InferenceSession(a+"encoder.onnx",so,providers=prov)
        self.ctc=ort.InferenceSession(a+"ctc_decoder.onnx",so,providers=prov)
        self.vocab=json.load(open(a+"vocab.json")); self.masks=json.load(open(a+"language_masks.json"))
    def logprobs(self,wav,lang):
        x=torch.from_numpy(wav)[None].to(self.d)
        sig,ln=self.pre(input_signal=x,length=torch.tensor([x.shape[-1]]).to(self.d))
        o,el=self.enc.run(["outputs","encoded_lengths"],{"audio_signal":sig.cpu().numpy(),"length":ln.cpu().numpy()})
        lp=self.ctc.run(["logprobs"],{"encoder_output":o})[0]
        lp=torch.from_numpy(lp[:,:,self.masks[lang]]).log_softmax(-1)[0]
        return lp,int(el[0])
    def greedy(self,lp,lang,blank=256):
        idx=torch.unique_consecutive(lp.argmax(-1)).tolist()
        return "".join(self.vocab[lang][i] for i in idx if i!=blank).replace("▁"," ").strip()
