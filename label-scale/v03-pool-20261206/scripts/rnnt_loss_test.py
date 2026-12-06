"""rnnt_loss_fast vs NeMo RNNTLoss(pytorch): value and gradient on random logits with ragged lengths."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch
from model_rnnt import rnnt_loss_fast
from nemo.collections.asr.losses.rnnt import RNNTLoss
torch.manual_seed(0); B,T,U,V=3,12,5,257
x=torch.randn(B,T,U+1,V); y=torch.randint(0,256,(B,U)); Tl=torch.tensor([12,9,7]); Ul=torch.tensor([5,3,4])
a=x.clone().requires_grad_(); la=rnnt_loss_fast(a.log_softmax(-1),y,Tl,Ul); la.sum().backward()
b=x.clone().requires_grad_(); L=RNNTLoss(num_classes=256,reduction="sum",loss_name="pytorch"); lb=L(log_probs=b,targets=y.int(),input_lengths=Tl.int(),target_lengths=Ul.int()); lb.sum().backward()
print("fast",la.sum().item(),"nemo",lb.item()); d=abs(la.sum().item()-lb.item()); g=(a.grad-b.grad).abs().max().item(); print("max|dloss| %.3g max|dgrad| %.3g"%(d,g))
assert d<1e-3 and g<1e-3 and torch.isfinite(a.grad).all(),"rnnt_loss_fast mismatch"
print("RNNT_LOSS_OK")
