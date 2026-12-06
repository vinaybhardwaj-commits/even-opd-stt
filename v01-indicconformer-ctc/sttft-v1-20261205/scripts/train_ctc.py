"""CTC fine-tune of the rebuilt IndicConformer-600M on Saaras-teacher consult audio (+~20% public speech per batch).
Tokenizer fixed. Small LR, early stopping on dev CER, checkpoints every eval, resumable (--resume picks work/ckpt/last.pt).
usage: train_ctc.py --work DIR --train data/train.jsonl --dev data/dev.jsonl [--public data/public.jsonl] --base base_ctc.pt"""
import os,sys,json,time,math,random,argparse,glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,torch,torch.nn.functional as F,soundfile as sf
from model_ctc import IndicCTC,Feat,Masks
from tok import Tok
from cer import cer
ap=argparse.ArgumentParser()
ap.add_argument("--work",required=True); ap.add_argument("--audio",required=True); ap.add_argument("--train"); ap.add_argument("--dev"); ap.add_argument("--public",default=None)
ap.add_argument("--base",required=True); ap.add_argument("--lr",type=float,default=2e-5); ap.add_argument("--max_sec",type=float,default=400.0)
ap.add_argument("--accum",type=int,default=3); ap.add_argument("--epochs",type=int,default=4); ap.add_argument("--eval_every",type=int,default=400)
ap.add_argument("--patience",type=int,default=4); ap.add_argument("--public_frac",type=float,default=0.2); ap.add_argument("--dev_n",type=int,default=1200)
ap.add_argument("--pub_mix",default="auto",help="FLEURS language mix 'kn:.59,hi:.28,te:.12' or 'auto' = the in-domain training-seconds mix"); ap.add_argument("--fleurs_dev_per_lang",type=int,default=150); ap.add_argument("--fleurs_guard",type=float,default=0.10)
ap.add_argument("--max_steps",type=int,default=0); ap.add_argument("--resume",action="store_true"); ap.add_argument("--seed",type=int,default=1)
a=ap.parse_args()
os.makedirs(a.work+"/ckpt",exist_ok=True); LOG=a.work+"/train.log"
def log(s):
    s=time.strftime("%H:%M:%S ")+s; print(s,flush=True); open(LOG,"a").write(s+"\n")
random.seed(a.seed); torch.manual_seed(a.seed); dev=os.environ.get("DEV","cuda")
vocab=json.load(open(os.path.dirname(a.base)+"/vocab.json")) if os.path.exists(os.path.dirname(a.base)+"/vocab.json") else None
toks={}
def tk(l):
    if l not in toks: toks[l]=Tok(l,vocab)
    return toks[l]
nofb=[0]
def load_man(p,src):
    out=[]
    for l in open(p):
        r=json.loads(l); r["src"]=src; r["path"]=r.get("path") or "%s/%s/%s.flac"%(a.audio,r["uid"],r["id"]); nofb[0]+=int(not r.get("ids")); r["ids"]=r.get("ids") or tk(r["lang"]).encode(r["text"])
        if len(r["ids"])<2 or tk(r["lang"]).unk_frac(r["ids"])>0.05: continue
        out.append(r)
    return out
train=load_man(a.train,"consult"); devs=load_man(a.dev,"consult"); random.shuffle(devs); devs=devs[:a.dev_n]
pub=load_man(a.public,"public") if a.public and os.path.exists(a.public) else []
# F5: FLEURS dev slice (never trained on) for the second early-stop guard; the rest of FLEURS is sampled with the in-domain language mix
fdev=[]; _rs=random.Random(12345)
for _l in ("kn","hi","te"):
    _x=[r for r in pub if r["lang"]==_l]; _rs.shuffle(_x); fdev+=_x[:a.fleurs_dev_per_lang]
_fd={r["id"] for r in fdev}; pub=[r for r in pub if r["id"] not in _fd]
pubby={l:[r for r in pub if r["lang"]==l] for l in ("kn","hi","te")}
if a.pub_mix!="auto": mix={kv.split(":")[0]:float(kv.split(":")[1]) for kv in a.pub_mix.split(",")}
else:
    _sec={l:sum(r["dur"] for r in train if r["lang"]==l) for l in ("kn","hi","te")}; mix=dict(_sec)
mix={l:mix.get(l,0.0) for l in pubby if pubby[l]}; _z=sum(mix.values()) or 1.0; mix={l:v/_z for l,v in mix.items()}
log("F3: rows without lattice-chosen ids (greedy fallback): %d"%nofb[0]); log("train utts %d (%.1f h) dev %d public %d (fleurs-dev %d) fleurs mix %s train mix %s"%(len(train),sum(r["dur"] for r in train)/3600,len(devs),len(pub),len(fdev),{l:round(v,3) for l,v in mix.items()},{l:round(sum(r["dur"] for r in train if r["lang"]==l)/max(1,sum(r["dur"] for r in train)),3) for l in ("kn","hi","te")}))
def batches(items,max_sec,shuffle=True):
    it=sorted(items,key=lambda r:r["dur"]); bs=[];cur=[];s=0
    for r in it:
        if cur and (s+r["dur"])>max_sec: bs.append(cur);cur=[];s=0
        cur.append(r);s+=r["dur"]
    if cur: bs.append(cur)
    if shuffle: random.shuffle(bs)
    return bs
def load_wavs(b): return [sf.read(r["path"],dtype="float32")[0] for r in b]
model=IndicCTC(); sd=torch.load(a.base,map_location="cpu"); model.load_state_dict(sd); model.to(dev)
feat=Feat(dev); K=Masks(dev)
from nemo.collections.asr.modules import SpectrogramAugmentation
spec=SpectrogramAugmentation(freq_masks=2,time_masks=5,freq_width=27,time_width=0.05).to(dev)
if os.environ.get("SMOKE_TRAIN"):      # code-path smoke on a memory-poor box: train only the head and the last layer
    for n_,p_ in model.named_parameters(): p_.requires_grad=("head" in n_ or "layers.23." in n_)
    model.freeze_bn()
opt=torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad],lr=a.lr,betas=(0.9,0.98),weight_decay=1e-3)
nb_epoch=len(batches(train,a.max_sec)); total=max(1,nb_epoch*a.epochs//a.accum)
if a.max_steps: total=min(total,a.max_steps)
def lr_at(s): 
    w=min(1.0,s/200); c=0.1+0.9*0.5*(1+math.cos(math.pi*min(1.0,s/total))); return a.lr*w*c
def loss_of(b,train_mode):
    wavs=load_wavs(b); ft,fl=feat(wavs)
    if train_mode: ft=spec(input_spec=ft,length=fl)
    with torch.autocast("cuda" if dev=="cuda" else "cpu",dtype=torch.bfloat16,enabled=(dev=="cuda")):
        lg,ol=model(ft,fl)
    lp=K.lang_logprobs(lg.float(),[r["lang"] for r in b])       # [B,T,257]
    tg=torch.tensor([i for r in b for i in r["ids"]],dtype=torch.long); tl=torch.tensor([len(r["ids"]) for r in b])
    loss=F.ctc_loss(lp.transpose(0,1),tg,ol.cpu(),tl,blank=256,reduction="sum",zero_infinity=True)/tl.sum()
    return loss,lp,ol
@torch.no_grad()
def evaluate(items=None):
    items=devs if items is None else items
    model.eval(); L=0;n=0;ce=[];bylang={}
    for b in batches(items,200,shuffle=False):
        loss,lp,ol=loss_of(b,False); L+=loss.item()*len(b); n+=len(b)
        for j,r in enumerate(b):
            idx=torch.unique_consecutive(lp[j,:int(ol[j])].argmax(-1)).tolist(); h=tk(r["lang"]).decode([i for i in idx if i!=256])
            c=cer(r["text"],h); ce.append(c); bylang.setdefault(r["lang"],[]).append(c)
    model.train(); return L/max(1,n),float(np.mean(ce)),{k:round(float(np.mean(v)),4) for k,v in bylang.items()}
@torch.no_grad()
def bn_assert():
    """F1 guard: with dropout off, train-mode logits must equal eval-mode logits (BatchNorm must not be on batch statistics)."""
    ok,nbn=model.bn_is_identity(); assert ok,"BN placeholders are not identity"
    clips=(devs[:2]+train[:1]) if len(devs)>=2 else train[:3]; clips=clips[:3]
    ft,fl=feat(load_wavs(clips)); drops=[(m,m.p) for m in model.modules() if isinstance(m,torch.nn.Dropout)]
    for m,_ in drops: m.p=0.0
    model.eval(); le,_=model(ft,fl); model.train(); lt,_=model(ft,fl)
    for m,p0 in drops: m.p=p0
    d=(le-lt).abs().max().item(); same=bool((le.argmax(-1)==lt.argmax(-1)).all())
    log("BN_ASSERT %d BN layers frozen identity; clips %d; dropout modules zeroed %d; max|logit_train-logit_eval| %.3e (limit 1e-4); argmax equal %s"%(nbn,len(clips),len(drops),d,same))
    assert d<1e-4 and same,"TRAIN/EVAL LOGIT MISMATCH %.3e"%d
    model.train()
bn_assert()
step=0;best=9;bad=0;ep0=0;fbase=None
if a.resume and os.path.exists(a.work+"/ckpt/last.pt"):
    c=torch.load(a.work+"/ckpt/last.pt",map_location="cpu"); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); step=c["step"]; best=c["best"]; bad=c["bad"]; ep0=c["epoch"]
    fbase=json.load(open(a.work+"/dev_base.json")).get("fleurs_cer"); log("RESUMED at step %d epoch %d best %.4f fleurs_base %s"%(step,ep0,best,fbase))
else:
    l,c,bl=evaluate(); log("BASE dev loss %.4f cer %.4f %s"%(l,c,bl)); best=c
    fbase=evaluate(fdev)[1] if fdev else None; log("BASE FLEURS-dev cer %s"%fbase); json.dump({"step":0,"cer":c,"by_lang":bl,"fleurs_cer":fbase},open(a.work+"/dev_base.json","w"))
model.train(); t0=time.time(); stop=False
for ep in range(ep0,a.epochs):
    bs=batches(train,a.max_sec); micro=0
    if step*a.accum>ep*len(bs)+len(bs): continue
    # public share: for every consult batch add public utts totalling ~public_frac of its seconds
    for bi,b in enumerate(bs):
        if pub and a.public_frac>0:
            need=sum(r["dur"] for r in b)*a.public_frac/(1-a.public_frac); extra=[];s=0
            ls=list(mix); ws=[mix[l] for l in ls]
            tries=0      # padded size of the batch (items x longest item) is what GPU memory sees; keep it <= 400 s so a 40 GB card does not OOM (random 20 s FLEURS clips padded 60 short utterances to 20 s)
            while s<need and tries<300:
                r=random.choice(pubby[random.choices(ls,ws)[0]]); cand=b+extra+[r]
                if len(cand)*max(x["dur"] for x in cand)<=400: extra.append(r); s+=r["dur"]
                else: tries+=1
            b=b+extra
        loss,_,_=loss_of(b,True); (loss/a.accum).backward(); micro+=1
        if micro%a.accum==0:
            for g in opt.param_groups: g["lr"]=lr_at(step)
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True); step+=1
            if os.path.exists(a.work+"/STOP"): log("STOP file: finishing"); stop=True
            if step%20==0: log("ep %d step %d/%d loss %.4f gn %.2f lr %.2e %.0fs"%(ep,step,total,loss.item(),gn,lr_at(step),time.time()-t0))
            if step%a.eval_every==0 or step>=total:
                l,c,bl=evaluate(); fc=evaluate(fdev)[1] if fdev else None; gbad=bool(fdev and fbase is not None and fc>fbase*(1+a.fleurs_guard))
                log("EVAL step %d dev loss %.4f cer %.4f %s (best %.4f) FLEURS-dev cer %s (base %s, guard %.0f%% -> %s)"%(step,l,c,bl,best,fc,fbase,100*a.fleurs_guard,"TRIPPED" if gbad else "ok"))
                torch.save({"model":model.state_dict(),"opt":opt.state_dict(),"step":step,"best":min(best,c),"bad":bad,"epoch":ep},a.work+"/ckpt/last.pt.tmp"); os.replace(a.work+"/ckpt/last.pt.tmp",a.work+"/ckpt/last.pt")
                if gbad: log("FLEURS GUARD: general-speech CER worsened >%.0f%% relative to base; stopping, best.pt stays the last checkpoint that passed"%(100*a.fleurs_guard)); stop=True
                elif c<best: best=c;bad=0; torch.save(model.state_dict(),a.work+"/ckpt/best.pt"); json.dump({"step":step,"cer":c,"by_lang":bl},open(a.work+"/dev_best.json","w")); log("NEW BEST")
                else:
                    bad+=1
                    if bad>=a.patience: log("EARLY STOP"); stop=True
                if step>=total: stop=True
            if stop: break
    if stop: break
log("TRAIN_DONE step %d best dev cer %.4f"%(step,best))
open(a.work+"/TRAIN_DONE","w").write(json.dumps({"step":step,"best_cer":best}))
