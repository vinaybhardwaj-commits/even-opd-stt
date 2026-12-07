"""v0.5 release decoder = recipe/scripts/decode_consults_v05.py + loop guard (debugB/collapse.py: word n-gram runs n=1..8, >=3 consecutive copies -> 2). Set DATA_DIR (default ./data). NO_GUARD=1 disables the guard. Original usage: decode_heldout.py whisper|conformer MODEL OUTDIR. Cuts each held-out consult into 30 s windows, decodes, writes OUTDIR/<uid>.json = {"segments":[{"start","end","text"}]} (the ft_tx format tm2.load_words / score_ftfill read). Resumable."""
import os,sys,json,csv,re,time
import numpy as np,torch,soundfile as sf,torchaudio
DD=os.environ.get('DATA_DIR','data'); GUARD=os.environ.get('NO_GUARD')!='1'
def collapse(t,maxk=2):
    w=t.split()
    for n in range(1,9):
        out=[];i=0
        while i<len(w):
            g=w[i:i+n];k=1
            while len(g)==n and w[i+k*n:i+(k+1)*n]==g: k+=1
            if k>=3: out+=g*maxk; i+=k*n
            else: out.append(w[i]); i+=1
        w=out
    return ' '.join(w)

eng,model_path,outdir=sys.argv[1:4]; os.makedirs(outdir,exist_ok=True); dev='cuda'
H={r['consult_uid']:r for r in csv.DictReader(open(DD+'/heldout600.tsv'),delimiter='\t')}
uids=[l.strip() for l in open(DD+'/heldout_572.txt') if l.strip()]
uids=uids[:int(os.environ.get("LIMIT","0")) or None]; _S=os.environ.get("SHARD","0/1").split("/"); uids=uids[int(_S[0])::int(_S[1])]   # SHARD=i/N: parallel decode on several GPUs
def load(u):
    x,sr=sf.read(DD+'/heldout_audio/%s.flac'%u,dtype='float32'); x=x if x.ndim==1 else x.mean(1)
    if sr!=16000: x=torchaudio.functional.resample(torch.from_numpy(x),sr,16000).numpy()
    return x
def chunks(x): return [x[i:i+480000] for i in range(0,len(x),480000)]
if eng=='whisper':
    from transformers import WhisperForConditionalGeneration,WhisperProcessor
    P=WhisperProcessor.from_pretrained(model_path); P.tokenizer.set_prefix_tokens(language=None,task='transcribe',predict_timestamps=False); pre=P.tokenizer.prefix_tokens
    M=WhisperForConditionalGeneration.from_pretrained(model_path,torch_dtype=torch.float16).to(dev).eval(); M.generation_config.forced_decoder_ids=None
    def dec(cs):
        out=[]
        for i in range(0,len(cs),16):
            f=P.feature_extractor(cs[i:i+16],sampling_rate=16000,return_tensors='pt').input_features.to(dev,torch.float16); di=torch.tensor([pre]*f.shape[0],device=dev)
            with torch.no_grad(): g=M.generate(input_features=f,decoder_input_ids=di,max_new_tokens=220,num_beams=1,do_sample=False)
            out+= [(collapse(t.strip()) if GUARD else t.strip()) for t in P.tokenizer.batch_decode(g,skip_special_tokens=True)]
        return out
else:
    import torch.nn as nn, sentencepiece as spm
    V3=os.environ['V3_W']; sys.path.insert(0,V3+'/scripts'); from model_ctc import IndicCTC,Feat,Masks; from tok import Tok
    SP=spm.SentencePieceProcessor(model_file=DD+'/latin_spm.model'); model=IndicCTC(); model.head_latin=nn.Linear(1024,SP.get_piece_size())
    model.load_state_dict(torch.load(model_path,map_location='cpu')); model.to(dev).eval(); feat=Feat(dev); K=Masks(dev); toks={}
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import unified_head_v2 as UH2
    def dec_ids(ids,lang):
        t=toks.setdefault(lang,Tok(lang)); out=[]; i=0
        if os.environ.get('UH_V2'): return UH2.decode_ids(ids,t,SP)
        while i<len(ids):
            j=i; nat=ids[i]<256
            while j<len(ids) and (ids[j]<256)==nat: j+=1
            g=ids[i:j]; out.append(t.decode(g) if nat else ''.join(SP.id_to_piece(k-257) for k in g).replace('▁',' ')); i=j
        return re.sub(r'\s+',' ',' '.join(out)).strip()
    def dec(cs,lang):
        out=[]
        for i in range(0,len(cs),8):
            ft,fl=feat(cs[i:i+8])
            with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                o,ol=model.encoder(audio_signal=ft,length=fl); h=o.transpose(1,2); lg=model.head(h)
            nat=K.lang_logprobs(lg.float(),[lang]*h.shape[0]); lp=torch.cat([nat,model.head_latin(h.float())],-1).log_softmax(-1)
            for j in range(h.shape[0]):
                idx=torch.unique_consecutive(lp[j,:int(ol[j])].argmax(-1)).tolist(); out.append(dec_ids([k for k in idx if k!=256],lang))
        return out
t0=time.time(); n=0
for u in uids:
    fo=f'{outdir}/{u}.json'
    if os.path.exists(fo): continue
    x=load(u); cs=chunks(x)
    if eng=='whisper': tx=dec(cs)
    else:
        l=H[u]['lang'].split('-')[0]; l=l if l in ('kn','hi','te') else 'hi'; tx=dec(cs,l)
    json.dump({'segments':[{'start':i*30.0,'end':min((i+1)*30.0,len(x)/16000),'text':t} for i,t in enumerate(tx)]},open(fo+'.tmp','w'),ensure_ascii=False); os.replace(fo+'.tmp',fo); n+=1
    if n%10==0: print('%d/%d %.0fs'%(n,len(uids),time.time()-t0),flush=True)
print('DECODE_DONE',n,flush=True)
