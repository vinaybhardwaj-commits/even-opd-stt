"""RELEASE v0.6 copy of recipe/scripts/decode_consults_v06.py (loop guard + compression-ratio retry + optional --hints). Data root: env DATA_DIR (default ./data). v06 decoder = decode_consults_v05_hints.py + LOOP GUARD (debugB: word n-gram run collapse, n=1..8, >=3 copies -> 2) + Whisper COMPRESSION-RATIO FALLBACK (zlib ratio > --cr 2.4 on a chunk of >=100 chars -> one retry sampled at temperature 0.2, kept if its ratio is lower). Flags: --hints <jsonl> (as v05_hints), --guard 0|1 (default 1; 0 = byte-identical to decode_consults_v05_hints.py), --max_new N (default 220 as v05; debugB suggests 440 only together with the guard), --cr 2.4.\nOriginal: usage: decode_heldout.py whisper|conformer MODEL OUTDIR. Cuts each held-out consult into 30 s windows, decodes, writes OUTDIR/<uid>.json = {"segments":[{"start","end","text"}]} (the ft_tx format tm2.load_words / score_ftfill read). Resumable."""
import os,sys,json,csv,re,time
import numpy as np,torch,soundfile as sf,torchaudio
DD=os.environ.get('DATA_DIR','data')
HINTS=None; _a=sys.argv
if "--hints" in _a: _i=_a.index("--hints"); HINTS=_a[_i+1]; del _a[_i:_i+2]   # per-consult decode prompt from the doctor's drug/test list (HINTS-DECODE.md)
def _opt(name,default,cast):
    v=default
    if name in sys.argv: i=sys.argv.index(name); v=cast(sys.argv[i+1]); del sys.argv[i:i+2]
    return v
GUARD=_opt('--guard',1,int); MAXNEW=_opt('--max_new',220,int); CR=_opt('--cr',2.4,float)
import zlib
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
def cratio(t): b=t.encode(); return len(b)/max(1,len(zlib.compress(b)))
NRETRY=[0,0]   # retries, retries kept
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
    HM={}; PT=120; SOP=P.tokenizer.convert_tokens_to_ids('<|startofprev|>')
    if HINTS:
        for l in open(HINTS): r=json.loads(l); HM[r['consult_uid']]=r
    def prompt_ids(u):
        """[<|startofprev|>] + tokens(' ' + 'h1, h2, ..., decoy1, decoy2, decoy3'), <=PT text tokens; hints (de-duplicated, in file order = frequency order) are cut from the tail so the 3 decoys always stay in."""
        r=HM.get(u)
        if not r: return []
        tk=lambda t: P.tokenizer.encode(' '+t,add_special_tokens=False)
        dec_=[d for d in r.get('decoys',[]) if d]; hs=[]; seen=set()
        for h in r['hints']:
            if h not in seen: seen.add(h); hs.append(h)
        while hs and len(tk(', '.join(hs+dec_)))>PT: hs.pop()
        ids=tk(', '.join(hs+dec_))[:PT]; PL=globals().setdefault('_PL',[0])
        if PL[0]<3: PL[0]+=1; print('PROMPT',u,len(ids),'tokens:',P.tokenizer.decode(ids),'| decoys',dec_,'in prompt',all(d in P.tokenizer.decode(ids) for d in dec_),flush=True)
        return [SOP]+ids
    def dec(cs,u=None):
        out=[]; pp=prompt_ids(u) if HINTS else []
        for i in range(0,len(cs),16):
            f=P.feature_extractor(cs[i:i+16],sampling_rate=16000,return_tensors='pt').input_features.to(dev,torch.float16); di=torch.tensor([pp+pre]*f.shape[0],device=dev)
            with torch.no_grad(): g=M.generate(input_features=f,decoder_input_ids=di,max_new_tokens=MAXNEW,num_beams=1,do_sample=False)
            if pp and g.shape[1]>di.shape[1] and torch.equal(g[0,:di.shape[1]].cpu(),di[0].cpu()): g=g[:,di.shape[1]:]   # drop the prompt echo
            txt=[t.strip() for t in P.tokenizer.batch_decode(g,skip_special_tokens=True)]
            if GUARD:
                for j,t in enumerate(txt):
                    if len(t)>=100 and cratio(t)>CR:   # Whisper compression-ratio fallback: retry once at temperature 0.2
                        NRETRY[0]+=1
                        with torch.no_grad(): g2=M.generate(input_features=f[j:j+1],decoder_input_ids=di[j:j+1],max_new_tokens=MAXNEW,num_beams=1,do_sample=True,temperature=0.2)
                        if pp and g2.shape[1]>di.shape[1] and torch.equal(g2[0,:di.shape[1]].cpu(),di[0].cpu()): g2=g2[:,di.shape[1]:]
                        t2=P.tokenizer.batch_decode(g2,skip_special_tokens=True)[0].strip()
                        if cratio(t2)<cratio(t): txt[j]=t2; NRETRY[1]+=1
                txt=[collapse(t) for t in txt]
            out+=txt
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
    if eng=='whisper': tx=dec(cs,u)
    else:
        l=H[u]['lang'].split('-')[0]; l=l if l in ('kn','hi','te') else 'hi'; tx=dec(cs,l)
    json.dump({'segments':[{'start':i*30.0,'end':min((i+1)*30.0,len(x)/16000),'text':t} for i,t in enumerate(tx)]},open(fo+'.tmp','w'),ensure_ascii=False); os.replace(fo+'.tmp',fo); n+=1
    if n%10==0: print('%d/%d %.0fs'%(n,len(uids),time.time()-t0),flush=True)
print('DECODE_DONE',n,'guard',GUARD,'cr_retries',NRETRY[0],'kept',NRETRY[1],flush=True)
