import os,glob,numpy as np,torch,onnx,onnxruntime as ort
from onnx import numpy_helper
S=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*"))[0]+"/assets/"
torch.manual_seed(0)
m=onnx.load(S+"rnnt_decoder.onnx"); I={i.name:numpy_helper.to_array(i) for i in m.graph.initializer}
emb=torch.from_numpy(I["prediction.embed.weight"])
def reorder(x):  # onnx iofc -> torch ifgo along dim0 (4H blocks)
    i,o,f,c=np.split(x,4,axis=0); return np.concatenate([i,f,c,o],0)
lstm=torch.nn.LSTM(640,640,num_layers=2,batch_first=True)
for l,(w,r,b) in enumerate([("onnx::LSTM_182","onnx::LSTM_183","onnx::LSTM_184"),("onnx::LSTM_202","onnx::LSTM_203","onnx::LSTM_204")]):
    W=I[w][0];R=I[r][0];B=I[b][0]; wb,rb=B[:2560],B[2560:]
    getattr(lstm,"weight_ih_l%d"%l).data=torch.from_numpy(reorder(W).copy()); getattr(lstm,"weight_hh_l%d"%l).data=torch.from_numpy(reorder(R).copy())
    getattr(lstm,"bias_ih_l%d"%l).data=torch.from_numpy(reorder(wb).copy()); getattr(lstm,"bias_hh_l%d"%l).data=torch.from_numpy(reorder(rb).copy())
sess=ort.InferenceSession(S+"rnnt_decoder.onnx",providers=["CPUExecutionProvider"])
tg=np.array([[256,17,42,99,3]],dtype=np.int32)
h0=np.random.randn(2,1,640).astype(np.float32)*0.1; c0=np.random.randn(2,1,640).astype(np.float32)*0.1
o=sess.run(["outputs","states","162"],{"targets":tg,"target_length":np.array([5],dtype=np.int32),"states.1":h0,"onnx::Slice_3":c0})
with torch.no_grad():
    y,(h,c)=lstm(emb[torch.from_numpy(tg.astype(np.int64))],(torch.from_numpy(h0),torch.from_numpy(c0)))
print("pred net: onnx out",o[0].shape,"torch",tuple(y.transpose(1,2).shape),"max|d| outputs %.2e"%np.abs(o[0]-y.transpose(1,2).numpy()).max(),"state0 %.2e state1 %.2e"%(np.abs(o[1]-h.numpy()).max(),np.abs(o[2]-c.numpy()).max()))
def lin(name):
    mm=onnx.load(S+name+".onnx"); d={i.name:numpy_helper.to_array(i) for i in mm.graph.initializer}
    w=[v for k,v in d.items() if "MatMul" in k][0]; b=d["bias"]; L=torch.nn.Linear(w.shape[0],w.shape[1]); L.weight.data=torch.from_numpy(w.T.copy()); L.bias.data=torch.from_numpy(b.copy()); return L
je,jp,po=lin("joint_enc"),lin("joint_pred"),lin("joint_post_net_hi")
x=np.random.randn(1,7,1024).astype(np.float32); g=np.random.randn(1,7,640).astype(np.float32)
def run(n,a): s=ort.InferenceSession(S+n+".onnx",providers=["CPUExecutionProvider"]); return s.run(None,{"input":a})[0]
with torch.no_grad():
    print("joint_enc max|d| %.2e"%np.abs(run("joint_enc",x)-je(torch.from_numpy(x)).numpy()).max(),"joint_pred %.2e"%np.abs(run("joint_pred",g)-jp(torch.from_numpy(g)).numpy()).max(),"post_hi %.2e"%np.abs(run("joint_post_net_hi",g)-po(torch.from_numpy(g)).numpy()).max())
# loss paths on CPU
from nemo.collections.asr.losses.rnnt import RNNTLoss, NUMBA_RNNT_AVAILABLE, WARP_RNNT_AVAILABLE
print("NUMBA_RNNT_AVAILABLE",NUMBA_RNNT_AVAILABLE,"WARP_RNNT_AVAILABLE",WARP_RNNT_AVAILABLE)
B,T,U,V=2,30,6,257
logits=torch.randn(B,T,U+1,V,requires_grad=True); tgt=torch.randint(0,256,(B,U)); fl=torch.tensor([30,25]); tl=torch.tensor([6,5])
loss=RNNTLoss(num_classes=V-1,loss_name="pytorch",reduction="mean_batch")(log_probs=logits,targets=tgt,input_lengths=fl,target_lengths=tl); loss.backward()
print("NeMo RNNTLoss(pytorch, blank=256) cpu ok: loss %.3f grad finite %s"%(loss.item(),bool(torch.isfinite(logits.grad).all())))
import torchaudio
l2=torchaudio.functional.rnnt_loss(logits.detach(),tgt.int(),fl.int(),tl.int(),blank=256,reduction="mean"); print("torchaudio rnnt_loss ok %.3f"%l2.item())
