"""Acceptance test: rebuilt torch RNNT heads vs the public ONNX parts. (1) decoder step outputs/states on random tokens, (2) joint_enc/joint_pred/post nets on random tensors, (3) greedy text of torch vs ONNX on N dev utterances with the ONNX ENCODER output fed to both.
usage: rnnt_equiv.py [N_per_lang]   -> logs/rnnt_equiv.json   (prints RNNT_EQUIV_OK or fails)"""
import os,sys,json,random
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from model_rnnt import *; from cer import cer
import onnxruntime as ort,soundfile as sf
A=assets_dir(); N=int(sys.argv[1]) if len(sys.argv)>1 else 2
so=ort.SessionOptions(); so.intra_op_num_threads=4
S={n:ort.InferenceSession(A+n+".onnx",so,providers=["CPUExecutionProvider"]) for n in ("encoder","rnnt_decoder","joint_enc","joint_pred","joint_pre_net","joint_post_net_kn","joint_post_net_hi","joint_post_net_te")}
heads=load_base_heads().eval(); rep={}
rng=np.random.RandomState(0)
# (1) decoder step, 3 random steps chained
st_o=(np.zeros((2,1,640),np.float32),np.zeros((2,1,640),np.float32)); st_t=None; md=0
for k in range(4):
    tok=int(rng.choice([SOS]+list(range(256))))
    g_o,_,s0,s1=S["rnnt_decoder"].run(["outputs","prednet_lengths","states","162"],{"targets":np.array([[tok]],dtype=np.int32),"target_length":np.array([1],dtype=np.int32),"states.1":st_o[0],"onnx::Slice_3":st_o[1]}); st_o=(s0,s1)
    g_o=S["joint_pred"].run(["output"],{"input":g_o.transpose(0,2,1)})[0]
    with torch.no_grad(): g_t,st_t=heads.pred(torch.tensor([[tok]]),st_t)
    md=max(md,float(np.abs(g_o-g_t.numpy()).max()),float(np.abs(s0-st_t[0].numpy()).max()),float(np.abs(s1-st_t[1].numpy()).max()))
rep["decoder_joint_pred_maxabs"]=md
# (2) joint enc and post nets
x=rng.randn(1,5,1024).astype(np.float32); je_o=S["joint_enc"].run(["output"],{"input":x})[0]
with torch.no_grad(): je_t=heads.je(torch.from_numpy(x)).numpy()
rep["joint_enc_maxabs"]=float(np.abs(je_o-je_t).max()); mp=0
for l in ("kn","hi","te"):
    j=rng.randn(1,3,640).astype(np.float32); o=S["joint_post_net_"+l].run(["output"],{"input":S["joint_pre_net"].run(["output"],{"input":j})[0]})[0]
    with torch.no_grad(): t=heads.post[l](torch.relu(torch.from_numpy(j))).numpy()
    mp=max(mp,float(np.abs(o-t).max()))
rep["post_nets_maxabs"]=mp
# (3) greedy text on real dev audio (ONNX encoder output into both decoders)
V2=W.replace("v3","v2"); vocab=json.load(open(A+"vocab.json")); prep=torch.jit.load(A+"preprocessor.ts",map_location="cpu")
dev=[json.loads(l) for l in open(V2+"data/dev.jsonl")]; random.Random(5).shuffle(dev); rows=[]
def onnx_greedy(enc,lang):
    je=torch.from_numpy(S["joint_enc"].run(["output"],{"input":enc.transpose(0,2,1)})[0]); hyp=[]; st=(np.zeros((2,1,640),np.float32),np.zeros((2,1,640),np.float32)); last=SOS
    for t in range(je.size(1)):
        f=je[:,t,:].unsqueeze(1); n=0
        while n<10:
            g,_,s0,s1=S["rnnt_decoder"].run(["outputs","prednet_lengths","states","162"],{"targets":np.array([[last]],dtype=np.int32),"target_length":np.array([1],dtype=np.int32),"states.1":st[0],"onnx::Slice_3":st[1]})
            g=S["joint_pred"].run(["output"],{"input":g.transpose(0,2,1)})[0]; j=S["joint_pre_net"].run(["output"],{"input":(f+torch.from_numpy(g)).numpy()})[0]
            p=int(torch.from_numpy(S["joint_post_net_"+lang].run(["output"],{"input":j})[0]).argmax(-1).item()); n+=1
            if p==256: break
            hyp.append(p); last=p; st=(s0,s1)
    return hyp
for lang in ("kn","hi","te"):
    for u in [u for u in dev if u["lang"]==lang and 4<=u["dur"]<=9][:N]:
        p=u["path"] if os.path.exists(u["path"]) else V2+"data/audio/%s/%s.flac"%(u["uid"],u["id"]); w,sr=sf.read(p,dtype="float32"); wt=torch.from_numpy(w).unsqueeze(0)
        f,l=prep(input_signal=wt,length=torch.tensor([wt.shape[-1]])); enc=S["encoder"].run(["outputs","encoded_lengths"],{"audio_signal":f.numpy(),"length":l.numpy()})[0]
        ho=onnx_greedy(enc,lang); ht=heads.greedy(torch.from_numpy(enc).transpose(1,2),torch.tensor([enc.shape[2]]),[lang])[0]
        to="".join(vocab[lang][i] for i in ho).replace("▁"," ").strip(); tt="".join(vocab[lang][i] for i in ht).replace("▁"," ").strip()
        rows.append({"id":u["id"],"lang":lang,"onnx":to,"torch":tt,"identical":ho==ht,"cer_onnx_vs_ref":cer(u["text"],to),"cer_torch_vs_ref":cer(u["text"],tt)}); print(rows[-1]["id"],lang,"identical",ho==ht,"cer onnx %.3f torch %.3f"%(rows[-1]["cer_onnx_vs_ref"],rows[-1]["cer_torch_vs_ref"]),flush=True)
rep["greedy_rows"]=rows; rep["greedy_all_identical"]=all(r["identical"] for r in rows)
json.dump(rep,open(W+"logs/rnnt_equiv.json","w"),ensure_ascii=False,indent=1)
print({k:v for k,v in rep.items() if k!="greedy_rows"})
assert rep["decoder_joint_pred_maxabs"]<1e-3 and rep["joint_enc_maxabs"]<1e-3 and rep["post_nets_maxabs"]<1e-3,"RNNT head mismatch vs ONNX"
assert rep["greedy_all_identical"] or max(abs(r["cer_onnx_vs_ref"]-r["cer_torch_vs_ref"]) for r in rows)<0.02,"greedy text differs from ONNX"
print("RNNT_EQUIV_OK")
