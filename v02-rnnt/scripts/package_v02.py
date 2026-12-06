"""Even OPD STT v0.2 package (IndicConformer-600M-multilingual, consult fine-tune, CTC + RNNT heads). Outputs in --out:
 <name>.nemo       tar (NeMo-style layout): model_config.yaml, model_weights.ckpt (encoder + shared CTC head), rnnt_heads.ckpt, vocab.json, language_masks.json, preprocessor.ts, model_ctc.py, model_rnnt.py, load_ft.py, README.md
 onnx_dropin/      encoder.onnx(+data), ctc_decoder.onnx, rnnt_decoder.onnx, joint_enc.onnx, joint_pred.onnx, joint_pre_net.onnx (ReLU, unchanged), joint_post_net_<lang>.onnx x22 -- SAME file names, input/output names and layouts as the public repo
                   (so the Mini router's model_onnx.py loads them), PLUS README.
 Equivalence (eval mode, m.eval() is called after EVERY torch.onnx.export): every exported file vs torch on random inputs, and greedy CTC and RNNT text torch-vs-ONNX on --n_real real dev utterances.  Writes DIR/equivalence.json; exit 1 on failure.
 Not deployed anywhere."""
import os,sys,json,argparse,tarfile,shutil,glob,random
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch,numpy as np
from model_ctc import IndicCTC
from model_rnnt import load_base_heads,SOS,BLANK
ap=argparse.ArgumentParser(); ap.add_argument("--enc",required=True); ap.add_argument("--heads",required=True); ap.add_argument("--base_dir",required=True); ap.add_argument("--out",required=True)
ap.add_argument("--name",default="indicconformer600m_consult_ft_v02"); ap.add_argument("--meta",default="{}"); ap.add_argument("--n_real",type=int,default=3); ap.add_argument("--dev",default=None,help="dev.jsonl with audio for the real-audio check")
ap.add_argument("--assets",default=None,help="public ONNX assets dir (for the unchanged joint_pre_net.onnx)"); ap.add_argument("--readme",default=None)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); torch.manual_seed(0)
m=IndicCTC(); sd=torch.load(a.enc,map_location="cpu"); sd=sd.get("model",sd); m.load_state_dict(sd); m.eval()
assert os.path.exists(a.heads),"--heads missing: refusing to fall back to base heads"; H=load_base_heads("cpu",a.heads).eval(); PL=list(H.post.keys())   # languages from the state dict, not from ONNX files
cfg={"model":"IndicConformer-600M-multilingual fine-tuned on Even consult audio (Even OPD STT v0.2): CTC head and RNNT heads","base":"ai4bharat/indic-conformer-600m-multilingual (MIT)",
 "encoder":{"_target_":"nemo.collections.asr.modules.ConformerEncoder","feat_in":80,"n_layers":24,"d_model":1024,"subsampling":"dw_striding","subsampling_factor":8,"subsampling_conv_channels":256,"ff_expansion_factor":4,"self_attention_model":"rel_pos","n_heads":8,"conv_kernel_size":9,"conv_norm_type":"batch_norm","use_bias":True,"untie_biases":True,"xscaling":True,"pos_emb_max_len":5000},
 "ctc_head":{"type":"linear","in":1024,"out":5633,"note":"shared; per language slice with language_masks.json (257 = 256 pieces + blank at 256), then log-softmax"},
 "rnnt_heads":{"prediction":"Embedding(5633,640)+LSTM(640)x2, fed LOCAL piece ids 0..255, SOS=5632","joint":"relu(joint_enc(enc)+joint_pred(pred)) -> joint_post_net_<lang> (640->257, blank 256)","trained":"RNNT loss on the frozen stage-A encoder"},
 "meta":json.loads(a.meta)}
tmp=a.out+"/_nemo"; shutil.rmtree(tmp,ignore_errors=True); os.makedirs(tmp)
json.dump(cfg,open(tmp+"/model_config.yaml","w"),indent=1); torch.save(sd,tmp+"/model_weights.ckpt"); torch.save(H.state_dict(),tmp+"/rnnt_heads.ckpt")
for f in ("vocab.json","language_masks.json","preprocessor.ts"):
    if os.path.exists(a.base_dir+"/"+f): shutil.copy(a.base_dir+"/"+f,tmp+"/"+f)
here=os.path.dirname(os.path.abspath(__file__))
for f in ("model_ctc.py","model_rnnt.py"): shutil.copy(here+"/"+f,tmp+"/"+f)
open(tmp+"/load_ft.py","w").write("import torch,model_ctc,model_rnnt\nm=model_ctc.IndicCTC(); m.load_state_dict(torch.load('model_weights.ckpt',map_location='cpu')); m.eval()   # CTC logits [B,T,5633]; slice with language_masks.json\nsd=torch.load('rnnt_heads.ckpt',map_location='cpu'); h=model_rnnt.RNNTHeads(sorted({k.split('.')[1] for k in sd if k.startswith('post.')})); h.load_state_dict(sd); h.eval()   # h.greedy(enc[B,T,1024],lens,langs)\n")
if a.readme and os.path.exists(a.readme): shutil.copy(a.readme,tmp+"/README.md")
nemo=a.out+"/"+a.name+".nemo"
with tarfile.open(nemo,"w") as t:
    for f in sorted(os.listdir(tmp)): t.add(tmp+"/"+f,arcname=f)
shutil.rmtree(tmp); print("NEMO_ARCHIVE",nemo,os.path.getsize(nemo),flush=True)
# ---------------- ONNX drop-ins (names as in the public repo)
d=a.out+"/onnx_dropin"; os.makedirs(d,exist_ok=True); rep={}
class Enc(torch.nn.Module):
    def __init__(s,e): super().__init__(); s.e=e
    def forward(s,audio_signal,length): o,l=s.e(audio_signal=audio_signal,length=length); return o,l
class CtcHead(torch.nn.Module):
    def __init__(s,h): super().__init__(); s.h=h
    def forward(s,encoder_output): return torch.nn.functional.log_softmax(s.h(encoder_output.transpose(1,2)),dim=-1)
class Dec(torch.nn.Module):          # public rnnt_decoder.onnx: targets[B,U] int32, target_length, states.1[2,B,640] (h), onnx::Slice_3[2,B,640] (c) -> outputs[B,640,U], prednet_lengths, states, 162
    def __init__(s,h): super().__init__(); s.embed=h.embed; s.lstm=h.lstm
    def forward(s,targets,target_length,h0,c0):
        o,(hn,cn)=s.lstm(s.embed(targets.long()),(h0,c0)); return o.transpose(1,2),target_length,hn,cn
class Lin(torch.nn.Module):
    def __init__(s,l,relu=False): super().__init__(); s.l=l; s.relu=relu
    def forward(s,x): return s.l(x)
def export(mod,args,path,inn,outn,dyn,op=17):
    torch.onnx.export(mod,args,path,input_names=inn,output_names=outn,dynamic_axes=dyn,opset_version=op,do_constant_folding=True); m.eval(); H.eval()      # m.eval() AFTER every export (D7)
try:
    export(Enc(m.encoder),(torch.randn(1,80,800),torch.tensor([800])),d+"/encoder.onnx",["audio_signal","length"],["outputs","encoded_lengths"],{"audio_signal":{0:"B",2:"T"},"length":{0:"B"},"outputs":{0:"B",2:"T2"},"encoded_lengths":{0:"B"}})
    export(CtcHead(m.head),(torch.randn(1,1024,100),),d+"/ctc_decoder.onnx",["encoder_output"],["logprobs"],{"encoder_output":{0:"B",2:"T"},"logprobs":{0:"B",1:"T"}})
    export(Dec(H),(torch.tensor([[5632]],dtype=torch.int32),torch.tensor([1],dtype=torch.int32),torch.zeros(2,1,640),torch.zeros(2,1,640)),d+"/rnnt_decoder.onnx",["targets","target_length","states.1","onnx::Slice_3"],["outputs","prednet_lengths","states","162"],
           {"targets":{0:"B",1:"U"},"target_length":{0:"B"},"states.1":{1:"B"},"onnx::Slice_3":{1:"B"},"outputs":{0:"B",2:"U"},"prednet_lengths":{0:"B"},"states":{1:"B"},"162":{1:"B"}})
    export(Lin(H.je),(torch.randn(1,5,1024),),d+"/joint_enc.onnx",["input"],["output"],{"input":{0:"B",1:"T"},"output":{0:"B",1:"T"}})
    export(Lin(H.jp),(torch.randn(1,5,640),),d+"/joint_pred.onnx",["input"],["output"],{"input":{0:"B",1:"T"},"output":{0:"B",1:"T"}})
    for l in PL: export(Lin(H.post[l]),(torch.randn(1,3,640),),d+"/joint_post_net_%s.onnx"%l,["input"],["output"],{"input":{0:"B",1:"T"},"output":{0:"B",1:"T"}})
    if a.assets and os.path.exists(a.assets+"/joint_pre_net.onnx"): shutil.copy(a.assets+"/joint_pre_net.onnx",d+"/joint_pre_net.onnx")
    print("ONNX_EXPORTED",len(os.listdir(d)),flush=True)
except Exception as e: print("ONNX_EXPORT_FAILED",type(e).__name__,str(e)[:400]); sys.exit(1)
# ---------------- equivalence (eval mode)
import onnxruntime as ort
so=ort.SessionOptions(); so.intra_op_num_threads=4
S=lambda n: ort.InferenceSession(d+"/"+n+".onnx",so,providers=["CPUExecutionProvider"])
sess={n:S(n) for n in ("encoder","ctc_decoder","rnnt_decoder","joint_enc","joint_pred")}; sess.update({"post_"+l:S("joint_post_net_"+l) for l in PL})
pre=ort.InferenceSession(d+"/joint_pre_net.onnx",so,providers=["CPUExecutionProvider"]) if os.path.exists(d+"/joint_pre_net.onnx") else None
rng=np.random.RandomState(1); md={}
x=rng.randn(1,80,1000).astype(np.float32)
with torch.no_grad(): ot,olt=m.encoder(audio_signal=torch.from_numpy(x),length=torch.tensor([1000]))
o=sess["encoder"].run(["outputs","encoded_lengths"],{"audio_signal":x,"length":np.array([1000],dtype=np.int64)}); md["encoder"]=float(np.abs(o[0]-ot.numpy()).max()); md["encoder_len_equal"]=bool(int(o[1][0])==int(olt[0]))
e=rng.randn(1,1024,50).astype(np.float32)
with torch.no_grad(): lt=torch.log_softmax(m.head(torch.from_numpy(e).transpose(1,2)),-1).numpy()
md["ctc_decoder"]=float(np.abs(sess["ctc_decoder"].run(["logprobs"],{"encoder_output":e})[0]-lt).max())
tk=np.array([[5632,3,77]],dtype=np.int32); h0=rng.randn(2,1,640).astype(np.float32)*0.1; c0=rng.randn(2,1,640).astype(np.float32)*0.1
od=sess["rnnt_decoder"].run(["outputs","prednet_lengths","states","162"],{"targets":tk,"target_length":np.array([3],dtype=np.int32),"states.1":h0,"onnx::Slice_3":c0})
with torch.no_grad(): ol_,(hn,cn)=H.lstm(H.embed(torch.from_numpy(tk).long()),(torch.from_numpy(h0),torch.from_numpy(c0)))
md["rnnt_decoder"]=max(float(np.abs(od[0]-ol_.transpose(1,2).numpy()).max()),float(np.abs(od[2]-hn.numpy()).max()),float(np.abs(od[3]-cn.numpy()).max()))
xe=rng.randn(1,6,1024).astype(np.float32)
with torch.no_grad(): md["joint_enc"]=float(np.abs(sess["joint_enc"].run(["output"],{"input":xe})[0]-H.je(torch.from_numpy(xe)).numpy()).max())
xp=rng.randn(1,6,640).astype(np.float32)
with torch.no_grad(): md["joint_pred"]=float(np.abs(sess["joint_pred"].run(["output"],{"input":xp})[0]-H.jp(torch.from_numpy(xp)).numpy()).max())
mp=0.0
for l in PL:
    with torch.no_grad(): mp=max(mp,float(np.abs(sess["post_"+l].run(["output"],{"input":xp})[0]-H.post[l](torch.from_numpy(xp)).numpy()).max()))
md["post_nets_max"]=mp; rep["max_abs_diff"]=md
ok=all(v<2e-3 for k,v in md.items() if isinstance(v,float)) and md["encoder_len_equal"]
# real audio: greedy text torch vs ONNX parts
real=[]
if a.dev and os.path.exists(a.dev) and a.n_real>0 and os.path.exists(a.base_dir+"/preprocessor.ts"):
    import soundfile as sf
    from model_ctc import Masks
    from tok import Tok
    prep=torch.jit.load(a.base_dir+"/preprocessor.ts",map_location="cpu"); vocab=json.load(open(a.base_dir+"/vocab.json")); masks=json.load(open(a.base_dir+"/language_masks.json"))
    rows=[json.loads(l) for l in open(a.dev)]; random.Random(2).shuffle(rows)
    def onnx_rnnt(enc,lang):
        je=torch.from_numpy(sess["joint_enc"].run(["output"],{"input":enc.transpose(0,2,1)})[0]); hyp=[]; st=(np.zeros((2,1,640),np.float32),np.zeros((2,1,640),np.float32)); last=SOS
        for t in range(je.size(1)):
            f=je[:,t,:].unsqueeze(1); n=0
            while n<10:
                g,_,s0,s1=sess["rnnt_decoder"].run(["outputs","prednet_lengths","states","162"],{"targets":np.array([[last]],dtype=np.int32),"target_length":np.array([1],dtype=np.int32),"states.1":st[0],"onnx::Slice_3":st[1]})
                g=sess["joint_pred"].run(["output"],{"input":g.transpose(0,2,1)})[0]; j=f+torch.from_numpy(g); j=torch.from_numpy(pre.run(["output"],{"input":j.numpy()})[0]) if pre else torch.relu(j)
                p=int(torch.from_numpy(sess["post_"+lang].run(["output"],{"input":j.numpy()})[0]).argmax(-1).item()); n+=1
                if p==256: break
                hyp.append(p); last=p; st=(s0,s1)
        return hyp
    for lang in ("kn","hi","te"):
        for r in [r for r in rows if r["lang"]==lang and 3<=r["dur"]<=9 and os.path.exists(r["path"])][:max(1,a.n_real//3)]:
            w,_=sf.read(r["path"],dtype="float32"); wt=torch.from_numpy(w).unsqueeze(0)
            with torch.no_grad():
                f,l=prep(input_signal=wt,length=torch.tensor([wt.shape[-1]])); enc_t,el=m.encoder(audio_signal=f,length=l); lg=m.head(enc_t.transpose(1,2)); lpt=lg[0][:,[i for i,b in enumerate(masks[lang]) if b]].log_softmax(-1)
                ctc_t=[q for q in torch.unique_consecutive(lpt.argmax(-1)).tolist() if q!=256]; rn_t=H.greedy(enc_t.transpose(1,2),el,[lang])[0]
            eo=sess["encoder"].run(["outputs","encoded_lengths"],{"audio_signal":f.numpy(),"length":l.numpy()})[0]
            lpo=sess["ctc_decoder"].run(["logprobs"],{"encoder_output":eo})[0][0][:,masks[lang]]; ctc_o=[q for q in torch.unique_consecutive(torch.from_numpy(lpo).argmax(-1)).tolist() if q!=256]; rn_o=onnx_rnnt(eo,lang)
            real.append({"id":r["id"],"lang":lang,"ctc_identical":ctc_t==ctc_o,"rnnt_identical":rn_t==rn_o})
    rep["real_audio"]=real; ok=ok and bool(real) and all(x["ctc_identical"] and x["rnnt_identical"] for x in real)
rep["ok"]=bool(ok); json.dump(rep,open(a.out+"/equivalence.json","w"),indent=1); print("EQUIVALENCE",json.dumps(rep)[:1500])
if a.readme and os.path.exists(a.readme): shutil.copy(a.readme,d+"/README.md")
print("PACKAGE_DONE" if ok else "PACKAGE_EQUIV_FAILED"); sys.exit(0 if ok else 1)
