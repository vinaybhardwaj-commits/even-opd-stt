"""v0.4 unified Whisper fine-tune (HF WhisperForConditionalGeneration, no forced language token: prefix = <sot><transcribe><notimestamps>), bf16, LR 1e-5, 10% warmup then cosine,
2 epochs, dev WER every 10% of steps, keeps best/ final/ last/ dirs. Heartbeat file every <=60 s, honours STOP (work/STOP or ../STOP). usage: train_whisper.py --work DIR [--model M] [--smoke]"""
import os,sys,json,time,math,random,argparse,threading,unicodedata,re
import numpy as np,torch,soundfile as sf
from transformers import WhisperForConditionalGeneration,WhisperProcessor
ap=argparse.ArgumentParser(); ap.add_argument('--work',required=True); ap.add_argument('--model',default='openai/whisper-large-v3'); ap.add_argument('--train',default='data/train.jsonl'); ap.add_argument('--dev',default='data/dev.jsonl')
ap.add_argument('--lr',type=float,default=1e-5); ap.add_argument('--epochs',type=float,default=2); ap.add_argument('--bs',type=int,default=8); ap.add_argument('--accum',type=int,default=4); ap.add_argument('--warm',type=float,default=0.10)
ap.add_argument('--eval_frac',type=float,default=0.10); ap.add_argument('--dev_n',type=int,default=600); ap.add_argument('--max_train',type=int,default=0); ap.add_argument('--max_steps',type=int,default=0); ap.add_argument('--resume',action='store_true'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--seed',type=int,default=7)
a=ap.parse_args(); os.makedirs(a.work,exist_ok=True); LOG=a.work+'/train.log'
def log(s):
    s=time.strftime('%H:%M:%S ')+s; print(s,flush=True); open(LOG,'a').write(s+'\n')
def hb():
    while True: open(a.work+'/heartbeat','w').write(str(int(time.time()))); time.sleep(60)
threading.Thread(target=hb,daemon=True).start()
def stopped(): return os.path.exists(a.work+'/STOP') or os.path.exists(os.path.dirname(os.path.abspath(a.work))+'/STOP') or os.path.exists(os.path.dirname(os.path.dirname(os.path.abspath(a.work)))+'/state/STOP')
def norm(t):
    t=unicodedata.normalize('NFC',t); t=''.join(' ' if unicodedata.category(c)[0] in 'PSC' and c!="'" else c for c in t); return re.sub(r'\s+',' ',t).strip()   # never [^\w]
try:
    from rapidfuzz.distance import Levenshtein as Lv; ed=lambda r,h: Lv.distance(r,h)
except Exception:
    def ed(r,h):
        d=list(range(len(h)+1))
        for i,x in enumerate(r,1):
            p=d[:]; d[0]=i
            for j,y in enumerate(h,1): d[j]=min(p[j]+1,d[j-1]+1,p[j-1]+(x!=y))
        return d[-1]
def wer(refs,hyps): return sum(ed(r.split(),h.split()) for r,h in zip(refs,hyps))/max(1,sum(len(r.split()) for r in refs))
random.seed(a.seed); torch.manual_seed(a.seed); dev='cuda' if torch.cuda.is_available() else 'cpu'; dt=torch.float32   # fp32 master weights + bf16 autocast (pure-bf16 AdamW at lr 1e-5 loses updates)
P=WhisperProcessor.from_pretrained(a.model); P.tokenizer.set_prefix_tokens(language=None,task='transcribe',predict_timestamps=False)
M=WhisperForConditionalGeneration.from_pretrained(a.model,torch_dtype=dt).to(dev); M.config.forced_decoder_ids=None; M.generation_config.forced_decoder_ids=None
if dev=='cuda': M.gradient_checkpointing_enable(); M.config.use_cache=False
prefix=P.tokenizer.prefix_tokens   # [sot, transcribe, notimestamps] - no language token
def rows(p,n=0): R=[json.loads(l) for l in open(p)]; return R[:n] if n else R
tr=rows(a.train,a.max_train); dv=rows(a.dev); random.Random(1).shuffle(dv); dv=dv[:a.dev_n]
if a.smoke: tr=[r for r in tr if r['lang']!='en'][:4]+[r for r in tr if r['lang']=='en'][:4]; dv=tr[:4]; a.bs=8; a.accum=1
def audio(w):
    out=[]; prev=None
    for p in w['parts']:
        x,sr=sf.read(p['path'],dtype='float32'); x=x if x.ndim==1 else x.mean(1)
        if prev is not None: out.append(np.zeros(int(min(2.0,max(0,p['t0']-prev))*16000),dtype='float32'))
        out.append(x); prev=p['t1']
    return np.concatenate(out)[:480000]
class DS(torch.utils.data.Dataset):
    def __init__(s,R): s.R=R
    def __len__(s): return len(s.R)
    def __getitem__(s,i): w=s.R[i]; return P.feature_extractor(audio(w),sampling_rate=16000,return_tensors='np').input_features[0],P.tokenizer(w['text']).input_ids[:440],w['text']
def coll(b):
    f=torch.tensor(np.stack([x[0] for x in b])); L=max(len(x[1]) for x in b); y=torch.full((len(b),L),-100,dtype=torch.long)
    for i,x in enumerate(b): y[i,:len(x[1])]=torch.tensor(x[1])
    return f,y,[x[2] for x in b]
nw=0 if a.smoke else 6
spe=max(1,len(tr)//(a.bs*a.accum)); total=int(spe*a.epochs); total=min(total,a.max_steps) if a.max_steps else total; WARM=max(1,round(a.warm*total)); EV=max(1,round(a.eval_frac*total))
log('train %d windows dev %d total steps %d warmup %d eval every %d dev %s'%(len(tr),len(dv),total,WARM,EV,dev))
opt=torch.optim.AdamW(M.parameters(),lr=a.lr,weight_decay=0.01)
def lr_at(s): return a.lr*(s+1)/WARM if s<WARM else a.lr*0.5*(1+math.cos(math.pi*min(1,(s-WARM)/max(1,total-WARM))))
@torch.no_grad()
def evaluate():
    M.eval(); H=[];R=[]; M.config.use_cache=True
    for f,y,t in torch.utils.data.DataLoader(DS(dv),batch_size=16,collate_fn=coll,num_workers=nw):
        di=torch.tensor([prefix]*len(t),device=dev)
        with torch.autocast(dev,dtype=torch.bfloat16,enabled=(dev=='cuda')): g=M.generate(input_features=f.to(dev,dt),decoder_input_ids=di,max_new_tokens=200,num_beams=1,do_sample=False)
        H+= [norm(h) for h in P.tokenizer.batch_decode(g,skip_special_tokens=True)]; R+=t
    M.train(); M.config.use_cache=(dev!='cuda'); return wer(R,H)
step=0; best=9.0; ep0=0; skip=0
if a.resume and os.path.exists(a.work+'/last/state.json'):
    st=json.load(open(a.work+'/last/state.json')); step=st['step']; best=st['best']; ep0=st['epoch']; skip=st['micro']; M=WhisperForConditionalGeneration.from_pretrained(a.work+'/last',torch_dtype=dt).to(dev); opt=torch.optim.AdamW(M.parameters(),lr=a.lr,weight_decay=0.01)
    if os.path.exists(a.work+'/last/opt.pt'): opt.load_state_dict(torch.load(a.work+'/last/opt.pt',map_location=dev))
    log('RESUMED step %d epoch %d micro %d best %.4f'%(step,ep0,skip,best))
else: w0=evaluate() if not a.smoke else None; log('BASE dev WER %s'%w0)
def save(d,extra=None):
    M.save_pretrained(a.work+'/'+d); P.save_pretrained(a.work+'/'+d); json.dump(extra or {},open(a.work+'/%s/state.json'%d,'w'))
import shutil
CKPT_SEC=float(os.environ.get('CKPT_SEC','900')); LASTSAVE=time.time()
def save_last_atomic(extra):
    save('last_tmp',extra); shutil.rmtree(a.work+'/last',ignore_errors=True); os.rename(a.work+'/last_tmp',a.work+'/last')
M.train(); t0=time.time(); stop=False; LS=[]
for ep in range(ep0,int(math.ceil(a.epochs))):
    order=list(range(len(tr))); random.Random(100+ep).shuffle(order); R=[tr[i] for i in order]; micro=0; opt.zero_grad(set_to_none=True)
    for bi,(f,y,_) in enumerate(torch.utils.data.DataLoader(DS(R),batch_size=a.bs,collate_fn=coll,num_workers=nw)):
        if ep==ep0 and bi<skip: micro=bi+1; continue
        with torch.autocast(dev,dtype=torch.bfloat16,enabled=(dev=='cuda')): loss=M(input_features=f.to(dev,dt),labels=y.to(dev)).loss
        (loss/a.accum).backward(); micro+=1; LS.append(loss.item())
        if micro%a.accum==0:
            for g in opt.param_groups: g['lr']=lr_at(step)
            gn=torch.nn.utils.clip_grad_norm_(M.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True); step+=1
            if stopped(): log('STOP file: finishing'); stop=True
            if time.time()-LASTSAVE>CKPT_SEC and not (step%EV==0 or step>=total or stop): save_last_atomic({'step':step,'best':best,'epoch':ep,'micro':micro}); LASTSAVE=time.time(); log('TIMED last/ saved at step %d'%step)
            if step%10==0 or a.smoke or step<=3: log('ep %d step %d/%d loss %.4f gn %.2f lr %.2e %.0fs'%(ep,step,total,np.mean(LS[-a.accum*10:]),gn,lr_at(step),time.time()-t0))
            if step%EV==0 or step>=total or stop:
                w=evaluate() if not a.smoke else 0.0; log('EVAL step %d dev WER %.4f (best %.4f)'%(step,w,best))
                if w<best or a.smoke:
                    best=w; save('best',{'step':step,'wer':w}); log('NEW BEST')
                save_last_atomic({'step':step,'best':best,'epoch':ep,'micro':micro}); LASTSAVE=time.time()   # after the best update
            if step>=total or stop: stop=True; break
    if stop: break
save('final',{'step':step,'best':best}); open(a.work+'/TRAIN_DONE','w').write(json.dumps({'step':step,'best_wer':best})); log('TRAIN_DONE step %d best WER %.4f'%(step,best))
