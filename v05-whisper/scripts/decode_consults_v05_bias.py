"""usage: decode_heldout.py whisper|conformer MODEL OUTDIR. Cuts each held-out consult into 30 s windows, decodes, writes OUTDIR/<uid>.json = {"segments":[{"start","end","text"}]} (the ft_tx format tm2.load_words / score_ftfill read). Resumable."""
import os,sys,json,csv,re,time
import numpy as np,torch,soundfile as sf,torchaudio
eng,model_path,outdir=sys.argv[1:4]; dev='cuda'
# --- bias copy (Exp 2): trie logit boost for the consult's prior-history hint items, no text prompt; loop guard (collapse) on ---
_HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,_HERE)
BIASES=[float(x) for x in os.environ.get('BIAS','0').split(',')]; GUARD=os.environ.get('GUARD','1')=='1'; UIDS=os.environ.get('UIDS_FILE')
HM={json.loads(l)['consult_uid']:json.loads(l) for l in open(_HERE+'/hints_frozen.jsonl')}
from collapse import collapse
def odir(b): return outdir if len(BIASES)==1 else '%s_b%g'%(outdir,b)
for b in BIASES: os.makedirs(odir(b),exist_ok=True)
H={r['consult_uid']:r for r in csv.DictReader(open('data/heldout600.tsv'),delimiter='\t')}
uids=[l.strip() for l in open(UIDS or 'data/heldout_572.txt') if l.strip()]
uids=uids[:int(os.environ.get("LIMIT","0")) or None]; _S=os.environ.get("SHARD","0/1").split("/"); uids=uids[int(_S[0])::int(_S[1])]   # SHARD=i/N: parallel decode on several GPUs
def load(u):
    x,sr=sf.read('data/heldout_audio/%s.flac'%u,dtype='float32'); x=x if x.ndim==1 else x.mean(1)
    if sr!=16000: x=torchaudio.functional.resample(torch.from_numpy(x),sr,16000).numpy()
    return x
def chunks(x): return [x[i:i+480000] for i in range(0,len(x),480000)]
if eng=='whisper':
    from transformers import WhisperForConditionalGeneration,WhisperProcessor
    P=WhisperProcessor.from_pretrained(model_path); P.tokenizer.set_prefix_tokens(language=None,task='transcribe',predict_timestamps=False); pre=P.tokenizer.prefix_tokens
    M=WhisperForConditionalGeneration.from_pretrained(model_path,torch_dtype=torch.float16).to(dev).eval(); M.generation_config.forced_decoder_ids=None
    from transformers import LogitsProcessor, LogitsProcessorList
    TK=P.tokenizer
    def build_trie(u):
        r=HM.get(u); root={}; n=0
        if not r: return root
        forms=[]
        for it in r['hint_items']: forms+=it['forms']
        forms+=[d for d in r.get('decoys',[]) if d]
        for f in dict.fromkeys(forms):
            if len(f.replace(' ',''))<4: continue
            for v in {' '+f, ' '+f.title(), ' '+f.capitalize(), f, f.capitalize(), ' '+f.upper()}:
                ids=TK.encode(v,add_special_tokens=False)
                node=root
                for t in ids: node=node.setdefault(t,{})
                node.setdefault(-1,{}); n+=1
        return root
    class TrieBoost(LogitsProcessor):
        """+b on the next token of every partial match (root = start of an item). Greedy: scores are not accumulated, so the failure-penalty undo is implicit (a boost applies only while the match is alive)."""
        def __init__(s_,root,b,plen,bsz): s_.root=root; s_.b=b; s_.plen=plen; s_.act=[[root] for _ in range(bsz)]; s_.seen=plen; s_.nb=0
        def __call__(s_,input_ids,scores):
            if s_.b==0 or not s_.root: return scores
            L=input_ids.shape[1]
            if L>s_.seen:   # advance each row's active node set with the token just emitted
                last=input_ids[:,-1].tolist(); s_.seen=L
                for i,t in enumerate(last):
                    na=[s_.root]
                    for nd in s_.act[i]:
                        c=nd.get(t)
                        if c is not None and c is not s_.root: na.append(c)
                    s_.act[i]=na
            for i in range(scores.shape[0]):
                ids=set()
                for nd in s_.act[i]: ids.update(k for k in nd if k!=-1)
                if ids: scores[i,list(ids)]+=s_.b; s_.nb+=1
            return scores
    def dec(cs,u=None,b=0.0):
        out=[]; root=build_trie(u) if b>0 else {}
        for i in range(0,len(cs),16):
            f=P.feature_extractor(cs[i:i+16],sampling_rate=16000,return_tensors='pt').input_features.to(dev,torch.float16); di=torch.tensor([pre]*f.shape[0],device=dev)
            kw={}
            if b>0 and root: kw['logits_processor']=LogitsProcessorList([TrieBoost(root,b,di.shape[1],f.shape[0])])
            with torch.no_grad(): g=M.generate(input_features=f,decoder_input_ids=di,max_new_tokens=220,num_beams=1,do_sample=False,**kw)
            out+= [t.strip() for t in P.tokenizer.batch_decode(g,skip_special_tokens=True)]
        return out
else:
    import torch.nn as nn, sentencepiece as spm
    V3=os.environ['V3_W']; sys.path.insert(0,V3+'/scripts'); from model_ctc import IndicCTC,Feat,Masks; from tok import Tok
    SP=spm.SentencePieceProcessor(model_file='data/latin_spm.model'); model=IndicCTC(); model.head_latin=nn.Linear(1024,SP.get_piece_size())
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
    if all(os.path.exists(f'{odir(b)}/{u}.json') for b in BIASES): continue
    x=load(u); cs=chunks(x)
    for b in BIASES:
        fo=f'{odir(b)}/{u}.json'
        if os.path.exists(fo): continue
        tx=dec(cs,u,b)
        if GUARD: tx=[collapse(t) for t in tx]
        json.dump({'segments':[{'start':i*30.0,'end':min((i+1)*30.0,len(x)/16000),'text':t} for i,t in enumerate(tx)]},open(fo+'.tmp','w'),ensure_ascii=False); os.replace(fo+'.tmp',fo)
    n+=1
    if n%10==0: print('%d/%d %.0fs'%(n,len(uids),time.time()-t0),flush=True)
print('DECODE_DONE',n,flush=True)
