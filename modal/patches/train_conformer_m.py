"""v0.4 unified IndicConformer CTC fine-tune with the Latin-extended head. Logits = log_softmax(cat[native lang slice (257 incl. blank=256) from the base 5633 head, NEW latin head 768]) => 1025 classes, Latin piece i -> id 257+i.
Copies sttft-v3 train_ctc.py: frozen BatchNorm + train/eval logit-equality assert, seeded per-epoch order, resume skips consumed micro-batches, last.pt saved after the best update, warmup 10% + cosine.
Token mapping, host-language resolution (en -> script/hi host) and Latin routing live in scripts/unified_head.py (v0.4-local).
usage: train_conformer.py --work DIR [--tiny] [--lang_check] (tiny = CPU stand-in encoder for the smoke test; real = sttft-v3 model_ctc.IndicCTC + base_ctc.pt)"""
import os,sys,json,time,math,random,argparse,threading,re,unicodedata,collections
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,soundfile as sf,sentencepiece as spm,torchaudio
ap=argparse.ArgumentParser(); ap.add_argument('--work',required=True); ap.add_argument('--train',default='data/train.jsonl'); ap.add_argument('--dev',default='data/dev.jsonl'); ap.add_argument('--spm',default='data/latin_spm.model')
ap.add_argument('--base',default=None); ap.add_argument('--v3',default=os.path.expanduser('~/oc/fable/sttft-v3-20261205/scripts')); ap.add_argument('--lr',type=float,default=5e-5); ap.add_argument('--epochs',type=float,default=3); ap.add_argument('--max_sec',type=float,default=300)
ap.add_argument('--accum',type=int,default=3); ap.add_argument('--warm',type=float,default=0.10); ap.add_argument('--eval_frac',type=float,default=0.10); ap.add_argument('--dev_n',type=int,default=600); ap.add_argument('--max_train',type=int,default=0); ap.add_argument('--max_steps',type=int,default=0)
ap.add_argument('--resume',action='store_true'); ap.add_argument('--tiny',action='store_true'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--seed',type=int,default=7)
ap.add_argument('--lang_check',action='store_true',help='before training: forward + CTC loss on one batch per language (+ code-mixed), assert finite')
a=ap.parse_args(); os.makedirs(a.work+'/ckpt',exist_ok=True); LOG=a.work+'/train.log'
def log(s):
    s=time.strftime('%H:%M:%S ')+s; print(s,flush=True); open(LOG,'a').write(s+'\n')
def hb():
    while True: open(a.work+'/heartbeat','w').write(str(int(time.time()))); time.sleep(60)
threading.Thread(target=hb,daemon=True).start()
def stopped(): return os.path.exists(a.work+'/STOP') or os.path.exists(os.path.dirname(os.path.abspath(a.work))+'/STOP') or os.path.exists(os.path.dirname(os.path.dirname(os.path.abspath(a.work)))+'/state/STOP')
random.seed(a.seed); torch.manual_seed(a.seed); dev='cuda' if torch.cuda.is_available() else 'cpu'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import unified_head as UH
SP=spm.SentencePieceProcessor(model_file=a.spm); NL=SP.get_piece_size(); BL=UH.BLANK
if a.tiny:
    class Tok:   # stand-in native tokenizer for the smoke only: one id per unicode char (hashed into 0..255)
        def __init__(s,l,v=None): pass
        def encode(s,t): return [ord(c)%256 for c in t if not c.isspace()]
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.enc=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,128)); s.bn=nn.BatchNorm1d(128); s.drop=nn.Dropout(0.1); s.head=nn.Linear(128,5633); s.freeze_bn()
        def freeze_bn(s):
            for m in s.modules():
                if isinstance(m,nn.BatchNorm1d): m.eval(); [p.requires_grad_(False) for p in m.parameters()]
        def train(s,mode=True): super().train(mode); s.freeze_bn(); return s
        def bn_is_identity(s): return True,1
        def forward(s,x,l): h=s.drop(s.enc(x)); h=s.bn(h.transpose(1,2)).transpose(1,2); return s.head(h),l,h
    mel=torchaudio.transforms.MelSpectrogram(16000,n_mels=64)
    class Feat:
        def __init__(s,d): pass
        def __call__(s,w): f=[mel(torch.from_numpy(x[:16000*25])).log1p().T for x in w]; l=torch.tensor([len(x) for x in f]); return nn.utils.rnn.pad_sequence(f,batch_first=True),l
    model=Net().to(dev); feat=Feat(dev); HID=128; mj=UH.local_masks_json(); NS=UH.NativeSlices.from_json(mj,dev) if mj else UH.NativeSlices.synthetic(device=dev)   # same slice selection code path as the real run
else:
    sys.path.insert(0,a.v3); from model_ctc import IndicCTC,Feat,Masks; from tok import Tok
    class Net(IndicCTC):
        def forward(s,x,l): lg,ol=super().forward(x,l); return lg,ol,None
    model=Net(); sd=torch.load(a.base,map_location='cpu'); model.load_state_dict(sd); model.to(dev); feat=Feat(dev); NS=UH.NativeSlices(Masks(dev).idx,dev); HID=1024
model.head_latin=nn.Linear(HID,NL).to(dev)                      # NEW latin rows; native rows/blank untouched
model.freeze_bn()
toks={}
def tk(l):
    if l not in toks: toks[l]=Tok(l)
    return toks[l]
def rows(p,n=0):
    R=[json.loads(l) for l in open(p)]; R=R[:n] if n else R
    for r in R: r['host']=UH.host_lang(r['lang'],r['text'],NS.langs); r['ids']=UH.encode(r['text'],tk(r['host']),SP)
    return [r for r in R if 2<=len(r['ids'])<=400]
tr=rows(a.train,a.max_train); tr_all=tr; dv=rows(a.dev); random.Random(1).shuffle(dv); dv=dv[:a.dev_n]
if a.smoke: tr=[r for r in tr if r['lang']!='en'][:4]+[r for r in tr if r['lang']=='en'][:4]; dv=tr[:4]
def wav(r):
    out=[]; prev=None
    for p in r['parts']:
        x,_=sf.read(p['path'],dtype='float32'); x=x if x.ndim==1 else x.mean(1)
        if prev is not None: out.append(np.zeros(int(min(2.0,max(0,p['t0']-prev))*16000),dtype='float32'))
        out.append(x); prev=p['t1']
    return np.concatenate(out)
def batches(items,ms,shuffle=True,rng=None):
    it=sorted(items,key=lambda r:r['dur']); bs=[];cur=[];s=0
    for r in it:
        if cur and s+r['dur']>ms: bs.append(cur);cur=[];s=0
        cur.append(r);s+=r['dur']
    if cur: bs.append(cur)
    if shuffle: (rng or random).shuffle(bs)
    return bs
def logp(b):
    ft,fl=feat([wav(r) for r in b])
    with torch.autocast(dev,dtype=torch.bfloat16,enabled=(dev=='cuda')):
        if a.tiny:
            lg,ol,h=model(ft,fl)
        else:
            o,ol=model.encoder(audio_signal=ft,length=fl); h=o.transpose(1,2); lg=model.head(h)
    lat=model.head_latin(h.float())
    return UH.unified_logprobs(NS.native_lp(lg.float(),[r['host'] for r in b]),lat),ol
def loss_of(b):
    lp,ol=logp(b); tg=torch.tensor([i for r in b for i in r['ids']]); tl=torch.tensor([len(r['ids']) for r in b])
    return F.ctc_loss(lp.transpose(0,1),tg,ol.cpu(),tl,blank=BL,reduction='sum',zero_infinity=True)/tl.sum()
from rapidfuzz.distance import Levenshtein as Lv
@torch.no_grad()
def evaluate():
    model.eval(); c=[];L=0;n=0
    for b in batches(dv,150,False):
        lp,ol=logp(b); L+=loss_of(b).item()*len(b); n+=len(b)
        for j,r in enumerate(b):
            idx=torch.unique_consecutive(lp[j,:int(ol[j])].argmax(-1)).tolist(); idx=[i for i in idx if i!=BL]
            h=[i for i in idx]; c.append(Lv.normalized_distance(r['ids'],h))   # id-sequence error rate (CER-like on pieces); word-level scoring is done by the decode eval
    model.train(); return L/max(1,n),float(np.mean(c))
@torch.no_grad()
def bn_assert():
    clips=(dv[:2]+tr[:1])[:3]; ft,fl=feat([wav(r) for r in clips]); drops=[(m,m.p) for m in model.modules() if isinstance(m,nn.Dropout)]
    for m,_ in drops: m.p=0.0
    model.eval(); le=model(ft,fl)[0]; model.train(); lt=model(ft,fl)[0]
    for m,p0 in drops: m.p=p0
    d=(le-lt).abs().max().item(); log('BN_ASSERT dropout modules zeroed %d; max|train-eval logit| %.3e (limit 1e-4)'%(len(drops),d)); assert d<1e-4,'TRAIN/EVAL MISMATCH'
    model.train()
for p in model.parameters(): p.requires_grad_(True)
model.freeze_bn()
if a.tiny is False and os.environ.get('SMOKE_TRAIN'): [p.requires_grad_(('head' in n or 'layers.23.' in n)) for n,p in model.named_parameters()]
bn_assert()
def lang_check():
    groups=collections.OrderedDict()
    for r in tr_all: groups.setdefault(r['lang'],[]); len(groups[r['lang']])<2 and groups[r['lang']].append(r)
    groups['code-mixed']=[r for r in tr_all if r['lang']!='en' and any(UH.is_latin(w) for w in r['text'].split()) and any(not UH.is_latin(w) for w in r['text'].split())][:2]
    with torch.no_grad():
        for g,b in groups.items():
            assert b,'LANGCHECK no rows for '+g
            l=loss_of(b).item(); nl=sum(i>=UH.LAT_OFF for r in b for i in r['ids']); nn_=sum(i<BL for r in b for i in r['ids'])
            log('LANGCHECK %s n=%d hosts=%s latin_ids=%d native_ids=%d loss %.4f'%(g,len(b),','.join(sorted({r['host'] for r in b})),nl,nn_,l)); assert l==l and l<1e9,'LANGCHECK loss not finite for '+g
    model.train(); log('LANGCHECK OK %d groups'%len(groups))
if a.lang_check: lang_check()
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,betas=(0.9,0.98),weight_decay=1e-3)
nb=len(batches(tr,a.max_sec)); spe=max(1,nb//a.accum); total=int(spe*a.epochs); total=min(total,a.max_steps) if a.max_steps else total; WARM=max(1,round(a.warm*total)); EV=max(1,round(a.eval_frac*total))
def lr_at(s): return a.lr*(s+1)/WARM if s<WARM else a.lr*0.5*(1+math.cos(math.pi*min(1,(s-WARM)/max(1,total-WARM))))
log('train %d windows (%.1f h) dev %d total steps %d warmup %d eval every %d'%(len(tr),sum(r['dur'] for r in tr)/3600,len(dv),total,WARM,EV))
step=0;best=9.0;ep0=0;mic0=0
if a.resume and os.path.exists(a.work+'/ckpt/last.pt'):
    c=torch.load(a.work+'/ckpt/last.pt',map_location='cpu'); model.load_state_dict(c['model']); opt.load_state_dict(c['opt']); step=c['step']; best=c['best']; ep0=c['epoch']; mic0=c['micro']; log('RESUMED step %d epoch %d micro %d'%(step,ep0,mic0))
else: l,c0=evaluate(); log('BASE dev loss %.4f err %.4f'%(l,c0)); best=c0
CKPT_SEC=float(os.environ.get('CKPT_SEC','900')); LASTSAVE=time.time()
model.train(); t0=time.time(); stop=False; LS=[]
for ep in range(ep0,int(math.ceil(a.epochs))):
    bs=batches(tr,a.max_sec,rng=random.Random(1000+ep)); micro=0; skip=mic0 if ep==ep0 else 0; opt.zero_grad(set_to_none=True)
    for bi,b in enumerate(bs):
        if bi<skip: micro=bi+1; continue
        loss=loss_of(b); (loss/a.accum).backward(); micro+=1; LS.append(loss.item())
        if micro%a.accum==0:
            for g in opt.param_groups: g['lr']=lr_at(step)
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True); step+=1
            if stopped(): log('STOP file: finishing'); stop=True
            if time.time()-LASTSAVE>CKPT_SEC and not (step%EV==0 or step>=total or stop): torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'step':step,'best':best,'epoch':ep,'micro':micro},a.work+'/ckpt/last.pt.tmp'); os.replace(a.work+'/ckpt/last.pt.tmp',a.work+'/ckpt/last.pt'); LASTSAVE=time.time(); log('TIMED last.pt saved at step %d'%step)
            if step%10==0 or a.smoke or step<=3: log('ep %d step %d/%d loss %.4f gn %.2f lr %.2e %.0fs'%(ep,step,total,np.mean(LS[-a.accum*10:]),gn,lr_at(step),time.time()-t0))
            if step%EV==0 or step>=total or stop:
                l,c=evaluate(); log('EVAL step %d dev loss %.4f err %.4f (best %.4f)'%(step,l,c,best))
                if c<best: best=c; torch.save(model.state_dict(),a.work+'/ckpt/best.pt'); log('NEW BEST')
                torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'step':step,'best':best,'epoch':ep,'micro':micro},a.work+'/ckpt/last.pt.tmp'); os.replace(a.work+'/ckpt/last.pt.tmp',a.work+'/ckpt/last.pt'); LASTSAVE=time.time()   # after the best update
            if step>=total or stop: stop=True; break
    if stop: break
torch.save(model.state_dict(),a.work+'/ckpt/final.pt'); open(a.work+'/TRAIN_DONE','w').write(json.dumps({'step':step,'best':best})); log('TRAIN_DONE step %d best %.4f'%(step,best))
