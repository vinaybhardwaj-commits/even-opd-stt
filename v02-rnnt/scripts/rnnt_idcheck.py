"""Settles whether the RNNT prediction-net embedding (5633x640) is indexed by LOCAL (0..255, as the HF inference code feeds it) or GLOBAL ids (language offset + local, SOS/blank = 5632).
Decodes dev utterances with the public ONNX parts using both conventions; whichever tracks the CTC output / reference is the one the model was trained with.
usage: rnnt_idcheck.py N_PER_LANG  -> logs/rnnt_idcheck.json"""
import os,sys,json,glob,random
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from cer import cer
import numpy as np,torch,onnxruntime as ort,soundfile as sf
A=HF_SNAP+"/assets/"; N=int(sys.argv[1]) if len(sys.argv)>1 else 5
prep=torch.jit.load(A+"preprocessor.ts",map_location="cpu"); so=ort.SessionOptions(); so.intra_op_num_threads=4
S={n:ort.InferenceSession(A+n+".onnx",so,providers=["CPUExecutionProvider"]) for n in ("encoder","ctc_decoder","rnnt_decoder","joint_enc","joint_pred","joint_pre_net","joint_post_net_kn","joint_post_net_hi","joint_post_net_te")}
masks=json.load(open(A+"language_masks.json")); vocab=json.load(open(A+"vocab.json")); SOS=5632
def encode(x):
    w=torch.from_numpy(x).unsqueeze(0); f,l=prep(input_signal=w,length=torch.tensor([w.shape[-1]]))
    return S["encoder"].run(["outputs","encoded_lengths"],{"audio_signal":f.numpy(),"length":l.numpy()})[0]
def ctc(enc,lang):
    lp=S["ctc_decoder"].run(["logprobs"],{"encoder_output":enc})[0][:,:,masks[lang]]; ix=torch.from_numpy(lp)[0].argmax(-1); ix=torch.unique_consecutive(ix)
    return "".join(vocab[lang][i] for i in ix if i!=256).replace("▁"," ").strip()
def rnnt(enc,lang,mode):
    je=torch.from_numpy(S["joint_enc"].run(["output"],{"input":enc.transpose(0,2,1)})[0]); idx=[i for i,b in enumerate(masks[lang]) if b]   # idx[local]->global; idx[256]==5632
    hyp=[SOS]; st=(np.zeros((2,1,640),np.float32),np.zeros((2,1,640),np.float32))
    def emb_id(t): return t if (t==SOS or mode=="local") else idx[t]
    for t in range(je.size(1)):
        f=je[:,t,:].unsqueeze(1); n=0
        while n<10:
            g,_,s0,s1=S["rnnt_decoder"].run(["outputs","prednet_lengths","states","162"],{"targets":np.array([[emb_id(hyp[-1])]],dtype=np.int32),"target_length":np.array([1],dtype=np.int32),"states.1":st[0],"onnx::Slice_3":st[1]})
            g=S["joint_pred"].run(["output"],{"input":g.transpose(0,2,1)})[0]; j=S["joint_pre_net"].run(["output"],{"input":(f+torch.from_numpy(g)).numpy()})[0]
            lg=S["joint_post_net_"+lang].run(["output"],{"input":j})[0]; p=int(torch.from_numpy(lg).log_softmax(-1).argmax(-1).item()); n+=1
            if p==256: break
            hyp.append(p); st=(s0,s1)
    return "".join(vocab[lang][i] for i in hyp if i!=SOS).replace("▁"," ").strip()
dev=[json.loads(l) for l in open(W.replace("v3","v2")+"data/dev.jsonl")]
random.Random(3).shuffle(dev); out=[]; res={}
for lang in ("kn","hi","te"):
    pick=[u for u in dev if u["lang"]==lang and 4<=u["dur"]<=10][:N]
    for u in pick:
        p=u["path"] if os.path.exists(u["path"]) else W.replace("v3","v2")+"data/audio/%s/%s.flac"%(u["uid"],u["id"])
        x,sr=sf.read(p,dtype="float32"); assert sr==16000
        e=encode(x); c=ctc(e,lang); rl=rnnt(e,lang,"local"); rg=rnnt(e,lang,"global")
        r={"id":u["id"],"lang":lang,"ref":u["text"],"ctc":c,"rnnt_local":rl,"rnnt_global":rg,"cer_ctc":cer(u["text"],c),"cer_local":cer(u["text"],rl),"cer_global":cer(u["text"],rg),"cer_local_vs_ctc":cer(c,rl),"cer_global_vs_ctc":cer(c,rg)}
        out.append(r); print(lang,u["id"],"CER vs ref ctc %.2f local %.2f global %.2f | vs ctc: local %.2f global %.2f"%(r["cer_ctc"],r["cer_local"],r["cer_global"],r["cer_local_vs_ctc"],r["cer_global_vs_ctc"]),flush=True)
for lang in ("kn","hi","te"):
    o=[r for r in out if r["lang"]==lang]
    if o: res[lang]={k:round(float(np.mean([r[k] for r in o])),3) for k in ("cer_ctc","cer_local","cer_global","cer_local_vs_ctc","cer_global_vs_ctc")}; res[lang]["n"]=len(o)
print(json.dumps(res)); json.dump({"summary":res,"rows":out},open(W+"logs/rnnt_idcheck.json","w"),ensure_ascii=False,indent=1)
