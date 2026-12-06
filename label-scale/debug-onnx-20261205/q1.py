import os,sys,json,time,gc,re
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
from model_ctc import IndicCTC,Feat,Masks
from cer import cer
import torch,numpy as np,onnxruntime as ort,soundfile as sf,onnx
torch.set_num_threads(4)
D=W+"out/pkg/onnx_dropin/"; A=HF_SNAP+"/assets/"
def P(*a): print(*a,flush=True)
def sess(p):
    so=ort.SessionOptions(); so.intra_op_num_threads=4; return ort.InferenceSession(p,so,providers=["CPUExecutionProvider"])
stage=sys.argv[1]
if stage=="weights":
    ft=torch.load(W+"out/best.pt",map_location="cpu"); ft=ft.get("model",ft)
    base=torch.load(W+"data/base/base_ctc.pt",map_location="cpu")
    def fp(a): a=np.asarray(a,dtype=np.float32).ravel(); return (a.size,)+tuple(np.round(a[:6].astype(np.float64),7))+(round(float(a[::997].sum()),3),)
    def index(sd):
        h={}
        for k,v in sd.items():
            if not k.startswith("encoder.") or v.dtype!=torch.float32: continue
            t=v.numpy(); h[fp(t)]=k
            if t.ndim==2: h[fp(t.T)]=k+"^T"
            if t.ndim==3 and t.shape[1]==1: pass
        return h
    hf,hb=index(ft),index(base)
    m=onnx.load(D+"encoder.onnx",load_external_data=False)
    res={"ft":0,"base_only":0,"neither":[],"n":0}
    for ini in m.graph.initializer:
        if ini.data_location!=onnx.TensorProto.EXTERNAL: continue
        loc={e.key:e.value for e in ini.external_data}["location"]
        dims=tuple(ini.dims); arr=np.fromfile(D+loc,dtype=np.float32)
        if arr.size!=int(np.prod(dims)): res["neither"].append((ini.name,"size")); continue
        res["n"]+=1; f=fp(arr)
        if f in hf: res["ft"]+=1
        elif f in hb: res["base_only"]+=1; P("STALE(base)",ini.name,hb[f])
        else: res["neither"].append((ini.name,dims))
    P("WEIGHTS external inits",res["n"],"match_ft",res["ft"],"match_base_only",res["base_only"],"neither",len(res["neither"]),res["neither"][:40])
    # does ft differ from base at all?
    nd=sum(1 for k in ft if k in base and ft[k].dtype==torch.float32 and not torch.equal(ft[k],base[k])); P("ft tensors differing from base:",nd,"of",len(ft))
    bnk=[k for k in ft if "batch_norm" in k and k.endswith("weight")]; P("BN weight ft==base:",all(torch.equal(ft[k],base[k]) for k in bnk), "running_var ft==base:",all(torch.equal(ft[k.replace('weight','running_var')],base[k.replace('weight','running_var')]) for k in bnk))
if stage in("randn_ft","randn_base"):
    m=IndicCTC(); sd=torch.load(W+("out/best.pt" if stage=="randn_ft" else "data/base/base_ctc.pt"),map_location="cpu"); sd=sd.get("model",sd); m.load_state_dict(sd); m.eval(); del sd; gc.collect()
    enc=sess((D if stage=="randn_ft" else A)+"encoder.onnx"); ctc=sess((D if stage=="randn_ft" else A)+"ctc_decoder.onnx")
    K=Masks()
    for T,seed in ((1000,0),(800,1)):
        g=torch.Generator().manual_seed(seed); xx=torch.randn(1,80,T,generator=g)
        o=enc.run(["outputs","encoded_lengths"],{"audio_signal":xx.numpy(),"length":np.array([T],dtype=np.int64)})
        with torch.no_grad(): ot,_=m.encoder(audio_signal=xx,length=torch.tensor([T])); lt=m.head(ot.transpose(1,2))
        d=np.abs(o[0]-ot.numpy()); P(stage,"T",T,"ENC max|d| %.3g mean|d| %.3g  max|out| %.3g  rel(max d / max out) %.2e"%(d.max(),d.mean(),np.abs(ot.numpy()).max(),d.max()/np.abs(ot.numpy()).max()))
        lo=ctc.run(["logprobs"],{"encoder_output":o[0]})[0]
        for L in ("hi","kn"):
            a=torch.from_numpy(lo)[0][:,K.idx[L]].log_softmax(-1); b=lt[0][:,K.idx[L]].log_softmax(-1)
            dd=(a-b).abs(); P("   %s LOGP max|d| %.3g  p99.9 %.3g  argmax agree %.4f"%(L,dd.max(),torch.quantile(dd.flatten()[::7],0.999),(a.argmax(-1)==b.argmax(-1)).float().mean()))
if stage=="real":
    m=IndicCTC(); sd=torch.load(W+"out/best.pt",map_location="cpu"); sd=sd.get("model",sd); m.load_state_dict(sd); m.eval(); del sd; gc.collect()
    enc=sess(D+"encoder.onnx"); ctc=sess(D+"ctc_decoder.onnx"); F=Feat("cpu"); K=Masks()
    def greedy(lp,L):
        idx=torch.unique_consecutive(lp.argmax(-1)).tolist(); return "".join(K.vocab[L][i] for i in idx if i!=256).replace("▁"," ").strip()
    rows=[json.loads(l) for l in open(W+"data/dev.jsonl")]
    import random; random.Random(7).shuffle(rows); rows=[r for r in rows if r["lang"] in("hi","kn","te")][:20]
    tot_e=tot_n=0; mx=[]; ag=[]
    for r in rows:
        wav,sr=sf.read(r["path"],dtype="float32"); assert sr==16000
        ft_,fl=F([wav])
        with torch.no_grad(): lg,ol=m(ft_,fl)
        n=int(ol[0]); a=K.lang_logprobs(lg,[r["lang"]])[0,:n]
        o=enc.run(["outputs","encoded_lengths"],{"audio_signal":ft_.numpy(),"length":fl.numpy().astype(np.int64)})
        lo=ctc.run(["logprobs"],{"encoder_output":o[0]})[0]; n2=int(o[1][0])
        b=torch.from_numpy(lo)[0][:n2][:,K.idx[r["lang"]]].log_softmax(-1)
        T=min(n,n2); dd=(a[:T]-b[:T]).abs(); mx.append(dd.max().item()); ag.append((a[:T].argmax(-1)==b[:T].argmax(-1)).float().mean().item())
        ht,ho=greedy(a,r["lang"]),greedy(b,r["lang"]); c=cer(ht,ho); tot_e+=c*max(1,len(ht.replace(" ",""))); tot_n+=max(1,len(ht.replace(" ","")))
        P(r["id"],r["lang"],"frames",n,n2,"max|dlogp| %.3g mean %.2e argmax_agree %.4f CER(torch,onnx) %.4f"%(dd.max(),dd.mean(),ag[-1],c))
        if c>0: P("  T:",ht[:160]); P("  O:",ho[:160])
    P("REAL20 max|dlogp| worst %.3g median %.3g ; argmax agree min %.4f ; pooled CER torch-vs-onnx %.5f"%(max(mx),float(np.median(mx)),min(ag),tot_e/tot_n))
if stage=="repro":
    # 1) does torch.onnx.export leave a fresh (training=True) wrapper -> submodules in train mode? tiny module, cheap
    import io
    class Enc(torch.nn.Module):
        def __init__(s,e): super().__init__(); s.e=e
        def forward(s,x): return s.e(x)
    inner=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.Dropout(0.1),torch.nn.BatchNorm1d(4)); inner.eval()
    w=Enc(inner); P("wrapper.training before export",w.training,"inner.training",inner.training)
    torch.onnx.export(w,(torch.randn(2,4),),io.BytesIO(),opset_version=17)
    P("after export: inner.training",inner.training,"dropout.training",inner[1].training,"bn.training",inner[2].training, "torch",torch.__version__)
    # 2) reproduce packager reference: ft encoder in TRAIN mode vs ONNX on randn T=1000
    m=IndicCTC(); sd=torch.load(W+"out/best.pt",map_location="cpu"); sd=sd.get("model",sd); m.load_state_dict(sd); del sd; gc.collect()
    enc=sess(D+"encoder.onnx"); xx=torch.randn(1,80,1000,generator=torch.Generator().manual_seed(0))
    o=enc.run(["outputs","encoded_lengths"],{"audio_signal":xx.numpy(),"length":np.array([1000],dtype=np.int64)})[0]
    for label,setup in (("eval (fresh)",lambda: m.eval()),("encoder.train() [dropout+BN batch-stats]",lambda: m.encoder.train()),("train, dropout off (BN batch-stats only)",lambda: [setattr(d,'p',0.0) for d in m.modules() if isinstance(d,torch.nn.Dropout)])):
        setup()
        with torch.no_grad(): ot,_=m.encoder(audio_signal=xx,length=torch.tensor([1000]))
        P("REPRO %-45s ENC max|d| %.3g"%(label,np.abs(o-ot.numpy()).max()))
