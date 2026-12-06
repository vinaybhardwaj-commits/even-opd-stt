"""Package the best checkpoint. Outputs in --out:
 <name>.nemo            tar archive (NeMo-style layout): model_config.yaml, model_weights.ckpt (state dict of encoder+shared CTC head), vocab.json, language_masks.json, preprocessor.ts, load_ft.py, README
 onnx_dropin/           encoder.onnx (+external data) and ctc_decoder.onnx with the SAME input/output names as the public repo files, so the Mini router's model_onnx.py can load them
                        (CTC decoding only: RNNT heads are NOT retrained and are inconsistent with the fine-tuned encoder; the live router's primary path is RNNT, see README).
 Checks: ONNX vs torch max |dlogp| on a random 8 s signal. Not deployed anywhere."""
import os,sys,json,argparse,tarfile,shutil,io,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch,numpy as np
from model_ctc import IndicCTC
ap=argparse.ArgumentParser(); ap.add_argument("--ckpt",required=True); ap.add_argument("--base_dir",required=True); ap.add_argument("--out",required=True); ap.add_argument("--name",default="indicconformer600m_consult_ft_v1"); ap.add_argument("--meta",default="{}"); ap.add_argument("--skip_onnx",action="store_true")
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
m=IndicCTC(); sd=torch.load(a.ckpt,map_location="cpu"); sd=sd.get("model",sd); m.load_state_dict(sd); m.eval()
cfg={"model":"IndicConformer-600M-multilingual fine-tuned (CTC branch) on Even consult audio, teacher Saaras v4 + verified clinical spans","base":"ai4bharat/indic-conformer-600m-multilingual (MIT)","encoder":{"_target_":"nemo.collections.asr.modules.ConformerEncoder","feat_in":80,"n_layers":24,"d_model":1024,"subsampling":"dw_striding","subsampling_factor":8,"subsampling_conv_channels":256,"ff_expansion_factor":4,"self_attention_model":"rel_pos","n_heads":8,"conv_kernel_size":9,"conv_norm_type":"batch_norm","use_bias":True,"untie_biases":True,"xscaling":True,"pos_emb_max_len":5000},"head":{"type":"linear","in":1024,"out":5633,"note":"shared CTC head; per language, logits are sliced with language_masks.json (257 = 256 pieces + blank at index 256) then log-softmax"},"tokenizer":{"type":"vocab.json pieces unchanged (256 per language, blank = 256); training targets segmented by base-model CTC lattice Viterbi"},"meta":json.loads(a.meta)}
tmp=a.out+"/_nemo"; os.makedirs(tmp,exist_ok=True)
json.dump(cfg,open(tmp+"/model_config.yaml","w"),indent=1)         # JSON is valid YAML
torch.save(sd,tmp+"/model_weights.ckpt")
for f in ("vocab.json","language_masks.json"): shutil.copy(a.base_dir+"/"+f,tmp+"/"+f)
spm=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","spm")
if os.path.isdir(spm): shutil.copytree(spm,tmp+"/spm")
pre=os.path.expanduser(os.environ.get("PRE_TS","")) 
if pre and os.path.exists(pre): shutil.copy(pre,tmp+"/preprocessor.ts")
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)),"model_ctc.py"),tmp+"/model_ctc.py")
open(tmp+"/load_ft.py","w").write("import torch,model_ctc\nm=model_ctc.IndicCTC(); m.load_state_dict(torch.load('model_weights.ckpt',map_location='cpu')); m.eval()   # logits [B,T,5633]; slice with language_masks.json\n")
nemo=a.out+"/"+a.name+".nemo"
with tarfile.open(nemo,"w") as t:
    for f in os.listdir(tmp): t.add(tmp+"/"+f,arcname=f)
shutil.rmtree(tmp); print("NEMO_ARCHIVE",nemo,os.path.getsize(nemo))
if not a.skip_onnx:
    try:
        d=a.out+"/onnx_dropin"; os.makedirs(d,exist_ok=True)
        class Enc(torch.nn.Module):
            def __init__(s,e): super().__init__(); s.e=e
            def forward(s,audio_signal,length): o,l=s.e(audio_signal=audio_signal,length=length); return o,l
        class Head(torch.nn.Module):
            def __init__(s,h): super().__init__(); s.h=h
            def forward(s,encoder_output): return torch.nn.functional.log_softmax(s.h(encoder_output.transpose(1,2)),dim=-1)
        x=torch.randn(1,80,800); L=torch.tensor([800])
        torch.onnx.export(Enc(m.encoder),(x,L),d+"/encoder.onnx",input_names=["audio_signal","length"],output_names=["outputs","encoded_lengths"],dynamic_axes={"audio_signal":{0:"B",2:"T"},"length":{0:"B"},"outputs":{0:"B",2:"T2"},"encoded_lengths":{0:"B"}},opset_version=17,do_constant_folding=True)
        eo=torch.randn(1,1024,100)
        torch.onnx.export(Head(m.head),(eo,),d+"/ctc_decoder.onnx",input_names=["encoder_output"],output_names=["logprobs"],dynamic_axes={"encoder_output":{0:"B",2:"T"},"logprobs":{0:"B",1:"T"}},opset_version=17)
        import onnxruntime as ort
        s=ort.InferenceSession(d+"/encoder.onnx",providers=["CPUExecutionProvider"]); xx=torch.randn(1,80,1000)
        o=s.run(["outputs","encoded_lengths"],{"audio_signal":xx.numpy(),"length":np.array([1000],dtype=np.int64)})
        with torch.no_grad(): ot,_=m.encoder(audio_signal=xx,length=torch.tensor([1000]))
        print("ONNX_EQUIV max|d| %.3g"%np.abs(o[0]-ot.numpy()).max(),"out frames",o[0].shape)
    except Exception as e: print("ONNX_EXPORT_FAILED",type(e).__name__,str(e)[:300])
print("PACKAGE_DONE")
