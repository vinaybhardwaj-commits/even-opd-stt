"""v0.2 stage B: the RNNT heads of IndicConformer-600M-multilingual rebuilt in PyTorch from the public ONNX assets (rnnt_decoder, joint_enc, joint_pred, joint_pre_net = ReLU, 22 joint_post_net_<lang>).
Prediction net: Embedding(5633,640) + 2-layer LSTM(640). Token ids fed to the embedding are the LOCAL per-language ids 0..255 (SOS = 5632); evidence: logs/rnnt_idcheck.json.
Joint: relu(joint_enc(enc)+joint_pred(pred)) -> post_net[lang] (640->257, blank = 256).
ONNX LSTM gate order is i,o,f,c; torch is i,f,g,o: rows are permuted at load time and the two ONNX bias halves (Wb, Rb) map to bias_ih / bias_hh."""
import os,sys,json,re,glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np,torch,torch.nn as nn
SOS=5632; BLANK=256; H=640
def assets_dir(): return HF_SNAP+"/assets/"
def post_langs(A=None):
    A=A or assets_dir(); return sorted(re.match(r"joint_post_net_(.+)\.onnx",os.path.basename(f)).group(1) for f in glob.glob(A+"joint_post_net_*.onnx"))
def _perm(w): i,o,f,c=w.split(H,0); return torch.cat([i,f,c,o],0)
class RNNTHeads(nn.Module):
    def __init__(self,langs):
        super().__init__(); self.embed=nn.Embedding(5633,H); self.lstm=nn.LSTM(H,H,num_layers=2,batch_first=True)
        self.je=nn.Linear(1024,H); self.jp=nn.Linear(H,H); self.post=nn.ModuleDict({l:nn.Linear(H,257) for l in langs})
    def pred(self,tok,state=None):                 # tok [B,U] long -> g [B,U,640], (h,c)
        o,st=self.lstm(self.embed(tok),state); return self.jp(o),st
    def joint(self,f,g,langs):                      # f [B,T,640] (= je(enc)), g [B,U1,640] -> logits [B,T,U1,257]
        h=torch.relu(f.unsqueeze(2)+g.unsqueeze(1)); out=h.new_zeros(h.shape[0],h.shape[1],h.shape[2],257)
        for l in set(langs):
            ix=[b for b,x in enumerate(langs) if x==l]; out[ix]=self.post[l](h[ix])
        return out
    @torch.no_grad()
    def greedy(self,enc,lens,langs,max_sym=10):     # enc [B,T,1024]; batched; <=max_sym symbols per frame (the HF code uses 10) -> list of local-id lists
        B,T,_=enc.shape; f=self.je(enc); dev=enc.device
        g,st=self.pred(torch.full((B,1),SOS,dtype=torch.long,device=dev)); hyps=[[] for _ in range(B)]; lens=lens.to(dev)
        groups={l:torch.tensor([b for b,x in enumerate(langs) if x==l],device=dev) for l in set(langs)}
        for t in range(T):
            act=(t<lens)
            for _ in range(max_sym):
                h=torch.relu(f[:,t:t+1]+g)[:,0]; lg=h.new_zeros(B,257)
                for l,ix in groups.items(): lg[ix]=self.post[l](h[ix])
                p=lg.argmax(-1); emit=(p!=BLANK)&act
                if not bool(emit.any()): break
                g2,st2=self.pred(p.clamp(max=255).unsqueeze(1),st); m=emit.view(B,1,1); m2=emit.view(1,B,1)
                g=torch.where(m,g2,g); st=(torch.where(m2,st2[0],st[0]),torch.where(m2,st2[1],st[1]))
                for b in emit.nonzero().flatten().tolist(): hyps[b].append(int(p[b]))
        return hyps
def onnx_heads_state(A=None):
    import onnx
    from onnx import numpy_helper
    A=A or assets_dir(); T=lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()
    def inits(n): return {i.name:numpy_helper.to_array(i) for i in onnx.load(A+n+".onnx").graph.initializer}
    d=inits("rnnt_decoder"); sd={"embed.weight":T(d["prediction.embed.weight"])}
    for li,(w,r,b) in enumerate((("onnx::LSTM_182","onnx::LSTM_183","onnx::LSTM_184"),("onnx::LSTM_202","onnx::LSTM_203","onnx::LSTM_204"))):
        sd["lstm.weight_ih_l%d"%li]=_perm(T(d[w][0])); sd["lstm.weight_hh_l%d"%li]=_perm(T(d[r][0]))
        bb=T(d[b][0]); sd["lstm.bias_ih_l%d"%li]=_perm(bb[:4*H]); sd["lstm.bias_hh_l%d"%li]=_perm(bb[4*H:])
    def lin(n,pre):
        x=inits(n); w=[v for k,v in x.items() if v.ndim==2][0]; b=[v for k,v in x.items() if v.ndim==1][0]; sd[pre+".weight"]=T(w.T); sd[pre+".bias"]=T(b)
    lin("joint_enc","je"); lin("joint_pred","jp")
    for l in post_langs(A): lin("joint_post_net_"+l,"post."+l)
    return sd
def load_base_heads(device="cpu",path=None):
    """base heads: from a saved state dict (path or env RNNT_BASE_HEADS; the GPU node has no ONNX assets) else rebuilt from the public ONNX parts"""
    path=path or os.environ.get("RNNT_BASE_HEADS")
    if path and os.path.exists(path): m=RNNTHeads(sorted(k[5:].split(".")[0] for k in torch.load(path,map_location="cpu") if k.startswith("post.") and k.endswith(".weight"))); m.load_state_dict(torch.load(path,map_location="cpu"))
    else: m=RNNTHeads(post_langs()); m.load_state_dict(onnx_heads_state())
    return m.to(device)

_NEG=-1e30
def rnnt_loss_fast(lp,y,T_len,U_len,blank=BLANK):
    """Vectorised RNNT loss (anti-diagonal forward algorithm; autograd backward). lp [B,T,U+1,V] LOG-probabilities, y [B,U] long labels (padding ignored), T_len/U_len [B] -> per-utterance NLL [B].
    NeMo's 'pytorch' loss loops over T*U cells in Python (backward took minutes per batch); this one has T+U+1 steps. Unit-tested against it (rnnt_loss_test.py)."""
    B,T,U1,V=lp.shape; dev=lp.device
    lb=lp[...,blank]                                                               # [B,T,U1]
    yy=torch.zeros(B,U1,dtype=torch.long,device=dev); yy[:,:y.shape[1]]=y.clamp(0,V-1)
    ll=lp.gather(3,yy.view(B,1,U1,1).expand(B,T,U1,1)).squeeze(-1)                 # [B,T,U1]: log p(y[u] | t,u)
    D=T+U1-1; d=torch.arange(D,device=dev)[:,None]; u=torch.arange(U1,device=dev)[None,:].expand(D,U1); t=d-u; valid=(t>=0)&(t<T); tc=t.clamp(0,T-1)
    LB=torch.where(valid,lb[:,tc,u],lb.new_full((),_NEG)); LL=torch.where(valid,ll[:,tc,u],ll.new_full((),_NEG))        # [B,D,U1] skewed to diagonals
    A=lp.new_full((B,U1),_NEG); A=torch.cat([A.new_zeros(B,1),A[:,1:]],1); As=[A]
    for dd in range(1,D):
        fb=A+LB[:,dd-1]; fl=torch.cat([A.new_full((B,1),_NEG),(A+LL[:,dd-1])[:,:-1]],1)
        A=torch.where(valid[dd].unsqueeze(0),torch.logaddexp(fb,fl),A.new_full((),_NEG)); As.append(A)
    As=torch.stack(As,0)                                                           # [D,B,U1]
    bi=torch.arange(B,device=dev); Tl=T_len.to(dev).long(); Ul=U_len.to(dev).long()
    return -(As[Tl-1+Ul,bi,Ul]+lb[bi,Tl-1,Ul])
