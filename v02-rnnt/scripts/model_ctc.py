"""IndicConformer-600M-multilingual rebuilt as a PyTorch/NeMo ConformerEncoder + shared CTC head, from the public ONNX assets
(the public repo ships no .nemo for the multilingual model). Numerics are checked against the ONNX encoder (verify_onnx_equiv.py)."""
import os,sys,re,json,math
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np,torch,torch.nn as nn
def make_encoder():
    from nemo.collections.asr.modules import ConformerEncoder
    return ConformerEncoder(feat_in=80,n_layers=24,d_model=1024,subsampling="dw_striding",subsampling_factor=8,subsampling_conv_channels=256,
        ff_expansion_factor=4,self_attention_model="rel_pos",n_heads=8,att_context_size=[-1,-1],xscaling=True,untie_biases=True,
        pos_emb_max_len=5000,conv_kernel_size=9,conv_norm_type="batch_norm",use_bias=True,dropout=0.1,dropout_pre_encoder=0.1,dropout_emb=0.0,dropout_att=0.1)
class IndicCTC(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=make_encoder(); self.head=nn.Linear(1024,5633); self.freeze_bn()
    # F1: the ONNX export folded the real BatchNorm into the depthwise conv, so the rebuilt encoder carries IDENTITY placeholders (mean 0, var 1, w sqrt(1+eps), b 0).
    # They are an exact identity ONLY in eval mode; in train mode BatchNorm switches to batch statistics and corrupts the activations. So BN is pinned to eval mode
    # and frozen for the whole of training (train() below re-pins it every time model.train() is called, e.g. after every evaluate()).
    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm):
                m.eval()
                for p in m.parameters(): p.requires_grad=False
    def train(self,mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm): m.eval()
        return self
    def bn_is_identity(self,tol=1e-6):
        eps=None; ok=True; n=0
        for m in self.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm):
                n+=1; sc=m.weight/torch.sqrt(m.running_var+m.eps)
                ok&=bool(torch.allclose(sc,torch.ones_like(sc),atol=tol)) and bool(torch.allclose(m.running_mean,torch.zeros_like(m.running_mean))) and bool(torch.allclose(m.bias,torch.zeros_like(m.bias)))
        return ok,n
    def forward(self,feats,lens):
        o,ol=self.encoder(audio_signal=feats,length=lens)          # [B,1024,T']
        return self.head(o.transpose(1,2)),ol                      # logits [B,T',5633]
def onnx_state(assets):
    import onnx
    from onnx import numpy_helper
    m=onnx.load(assets+"encoder.onnx"); g=m.graph
    init={i.name:numpy_helper.to_array(i) for i in g.initializer}
    sd={}
    def put(k,v): sd[k]=torch.from_numpy(np.ascontiguousarray(v)).float()
    for k,v in init.items():
        if k.startswith("layers.") or k.startswith("pre_encode."): put("__raw__"+k,v)
    # MatMul weights ([in,out] -> [out,in]) and folded conv by node name
    for n in g.node:
        nm=n.name
        if n.op_type=="MatMul" and any(i in init for i in n.input):
            w=[init[i] for i in n.input if i in init][0]
            if nm=="/pre_encode/out/MatMul": put("pre_encode.out.weight",w.T)
            else:
                mm=re.match(r"/layers\.(\d+)/(.+)/MatMul$",nm)
                if mm: put("layers.%s.%s.weight"%(mm.group(1),mm.group(2).replace("/",".")),w.T)
        elif n.op_type=="Conv":
            ins=[init[i] for i in n.input if i in init]
            mm=re.match(r"/layers\.(\d+)/conv/(pointwise_conv1|pointwise_conv2|depthwise_conv)/Conv$",nm)
            if mm: put("layers.%s.conv.%s.weight"%(mm.group(1),mm.group(2)),ins[0]); put("layers.%s.conv.%s.bias"%(mm.group(1),mm.group(2)),ins[1])
    for k in list(sd):
        if k.startswith("__raw__"):
            kk=k[7:]
            if kk.startswith("pre_encode.conv") or kk=="pre_encode.out.bias" or re.search(r"\.(bias|pos_bias_u|pos_bias_v)$",kk) or (kk.endswith(".weight") and ("norm_" in kk)): sd[kk]=sd[k]
            del sd[k]
    # LayerNorms are decomposed in ONNX as Mul(weight)/Add(bias) -> keys layers.N.norm_*.{weight,bias} already present as named initializers
    for i in range(24):
        for nm in ("norm_feed_forward1","norm_self_att","norm_conv","norm_feed_forward2","norm_out"):
            for p in ("weight","bias"):
                assert "layers.%d.%s.%s"%(i,nm,p) in sd,(i,nm,p)
        bn="layers.%d.conv.batch_norm."%i
        sd[bn+"weight"]=torch.full((1024,),math.sqrt(1+1e-5)); sd[bn+"bias"]=torch.zeros(1024)
        sd[bn+"running_mean"]=torch.zeros(1024); sd[bn+"running_var"]=torch.ones(1024); sd[bn+"num_batches_tracked"]=torch.tensor(0)
    c=onnx.load(assets+"ctc_decoder.onnx"); ci={i.name:numpy_helper.to_array(i) for i in c.graph.initializer}
    return sd,{"weight":torch.from_numpy(ci["language_ids"][:,:,0].copy()).float(),"bias":torch.from_numpy(ci["decoder_layers.0.bias"].copy()).float()}
def load_base(device="cpu"):
    assets=HF_SNAP+"/assets/"; m=IndicCTC()
    sd,h=onnx_state(assets)
    enc_sd={k:v for k,v in sd.items()}
    missing,unexp=m.encoder.load_state_dict(enc_sd,strict=False)
    miss=[k for k in missing if not k.startswith("pre_encode") or True]
    # allowed missing: buffers like pos_enc.pe (non persistent)
    miss=[k for k in miss if "pe" != k.split(".")[-1] and not k.endswith(".pe")]
    assert not miss,("missing keys",miss[:10]); assert not unexp,("unexpected",list(unexp)[:10])
    m.head.load_state_dict(h)
    return m.to(device)
class Feat:
    """frozen TorchScript preprocessor shipped with the base model (log-mel 80)"""
    def __init__(self,device):
        self.d=torch.device(device); self.p=torch.jit.load(HF_SNAP+"/assets/preprocessor.ts",map_location=self.d)
    @torch.no_grad()
    def __call__(self,wavs):                    # list of float32 np arrays
        L=torch.tensor([len(w) for w in wavs]); T=int(L.max())
        x=torch.zeros(len(wavs),T)
        for i,w in enumerate(wavs): x[i,:len(w)]=torch.from_numpy(w)
        f,fl=self.p(input_signal=x.to(self.d),length=L.to(self.d)); return f,fl
class Masks:
    def __init__(self,device="cpu"):
        m=json.load(open(HF_SNAP+"/assets/language_masks.json")); self.idx={k:torch.tensor([i for i,b in enumerate(v) if b],device=device) for k,v in m.items()}
        self.vocab=json.load(open(HF_SNAP+"/assets/vocab.json"))
    def lang_logprobs(self,logits,langs):      # logits [B,T,5633] -> [B,T,257] log-softmax over the language's slice
        out=[logits[b][:,self.idx[l]].log_softmax(-1) for b,l in enumerate(langs)]
        return torch.stack(out)
