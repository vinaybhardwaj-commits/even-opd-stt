"""v0.2 stage B: train ONLY the RNNT heads (prediction net, joint, 22 post-nets) on top of the FROZEN stage-A winner encoder, with the RNNT loss (NeMo RNNTLoss, pytorch backend).
Heads start from the public ONNX weights (model_rnnt.py, equivalence-tested). Targets = the same lattice-chosen local ids as stage A (train.jsonl 'ids'); SOS = 5632.
Eval every eval_frac of the steps: dev loss + dev CER with RNNT greedy AND with CTC (same encoder), per language; FLEURS-dev CER with RNNT. Best by dev RNNT CER (FLEURS guard like stage A).
usage: train_rnnt.py --work DIR --enc work/winner.pt --train data/train.jsonl --dev data/dev.jsonl [--public ...] [--smoke N --max_steps 20]"""
import os,sys,json,time,math,random,argparse
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,torch,torch.nn.functional as F,soundfile as sf
from model_ctc import IndicCTC,Feat,Masks,load_base
from model_rnnt import RNNTHeads,load_base_heads,SOS,BLANK,rnnt_loss_fast
from tok import Tok
from cer import cer
ap=argparse.ArgumentParser()
ap.add_argument("--work",required=True); ap.add_argument("--audio",default=None); ap.add_argument("--train",required=True); ap.add_argument("--dev",required=True); ap.add_argument("--public",default=None)
ap.add_argument("--enc",default=None,help="stage-A winner checkpoint (IndicCTC state dict). Omit (smoke only) to use the ONNX-derived base encoder")
ap.add_argument("--base_dir",default=None,help="dir with vocab.json (default: dirname of --enc or HF assets)")
ap.add_argument("--base_heads",default=None); ap.add_argument("--lr",type=float,default=3e-4); ap.add_argument("--epochs",type=int,default=3); ap.add_argument("--max_sec",type=float,default=200.0); ap.add_argument("--accum",type=int,default=2)
ap.add_argument("--eval_frac",type=float,default=0.10); ap.add_argument("--warm_frac",type=float,default=0.10); ap.add_argument("--dev_n",type=int,default=600); ap.add_argument("--public_frac",type=float,default=0.2)
ap.add_argument("--fleurs_dev_per_lang",type=int,default=100); ap.add_argument("--fleurs_guard",type=float,default=0.10); ap.add_argument("--max_steps",type=int,default=0); ap.add_argument("--resume",action="store_true"); ap.add_argument("--seed",type=int,default=1)
ap.add_argument("--smoke",type=int,default=0,help="CPU smoke: use only N training utterances (and N dev), print the loss every step"); ap.add_argument("--freeze_check",action="store_true")
a=ap.parse_args(); os.makedirs(a.work+"/ckpt",exist_ok=True); LOG=a.work+"/train.log"
def log(s):
    s=time.strftime("%H:%M:%S ")+s; print(s,flush=True); open(LOG,"a").write(s+"\n")
random.seed(a.seed); torch.manual_seed(a.seed); dev=os.environ.get("DEV","cuda" if torch.cuda.is_available() else "cpu")
from common import HF_SNAP
vocab=json.load(open((a.base_dir or (os.path.dirname(a.enc) if a.enc else HF_SNAP+"/assets"))+"/vocab.json")) if True else None
toks={}
def tk(l):
    if l not in toks: toks[l]=Tok(l,vocab)
    return toks[l]
def load_man(p,src):
    out=[]
    for l in open(p):
        r=json.loads(l); r["src"]=src
        if not r.get("path") or not os.path.exists(r["path"]): r["path"]="%s/%s/%s.flac"%(a.audio,r["uid"],r["id"]) if a.audio else r.get("path")
        if not r.get("path") or not os.path.exists(r["path"]): continue
        r["ids"]=r.get("ids") or tk(r["lang"]).encode(r["text"])
        if len(r["ids"])<2 or tk(r["lang"]).unk_frac(r["ids"])>0.05: continue
        out.append(r)
    return out
train=load_man(a.train,"consult"); devs=load_man(a.dev,"consult"); random.shuffle(devs); devs=devs[:a.dev_n]
pub=load_man(a.public,"public") if a.public and os.path.exists(a.public) else []
if a.smoke: train=[r for r in train if 3<=r["dur"]<=6][:a.smoke]; devs=[r for r in devs if 3<=r["dur"]<=6][:a.smoke]; pub=[]
fdev=[]; _rs=random.Random(12345)
for _l in ("kn","hi","te"):
    _x=[r for r in pub if r["lang"]==_l]; _rs.shuffle(_x); fdev+=_x[:a.fleurs_dev_per_lang]
_fd={r["id"] for r in fdev}; pub=[r for r in pub if r["id"] not in _fd]; pubby={l:[r for r in pub if r["lang"]==l] for l in ("kn","hi","te")}
_sec={l:sum(r["dur"] for r in train if r["lang"]==l) for l in ("kn","hi","te")}; mix={l:_sec[l] for l in pubby if pubby[l]}; _z=sum(mix.values()) or 1.0; mix={l:v/_z for l,v in mix.items()}
log("train utts %d (%.2f h) dev %d public %d fleurs-dev %d device %s"%(len(train),sum(r["dur"] for r in train)/3600,len(devs),len(pub),len(fdev),dev))
def batches(items,max_sec,shuffle=True,rng=None):
    it=sorted(items,key=lambda r:r["dur"]); bs=[];cur=[];s=0
    for r in it:
        if cur and (s+r["dur"])>max_sec: bs.append(cur);cur=[];s=0
        cur.append(r);s+=r["dur"]
    if cur: bs.append(cur)
    if shuffle: (rng or random).shuffle(bs)   # rng: seeded per epoch so a resumed run sees the same batch order
    return bs
def load_wavs(b): return [sf.read(r["path"],dtype="float32")[0] for r in b]
# frozen encoder (+ its CTC head for the CTC-vs-RNNT comparison)
if a.enc: model=IndicCTC(); model.load_state_dict(torch.load(a.enc,map_location="cpu")); model.to(dev)
else: model=load_base(dev)
model.eval()
for p in model.parameters(): p.requires_grad=False
feat=Feat(dev); K=Masks(dev)
heads=load_base_heads(dev,a.base_heads); heads.train()
from nemo.collections.asr.modules import SpectrogramAugmentation
spec=SpectrogramAugmentation(freq_masks=2,time_masks=5,freq_width=27,time_width=0.05).to(dev)
enc_sd0={k:v.detach().clone() for k,v in list(model.state_dict().items())[:50]}
opt=torch.optim.AdamW(heads.parameters(),lr=a.lr,betas=(0.9,0.98),weight_decay=1e-3)
nb=len(batches(train,a.max_sec)); spe=max(1,nb//a.accum); total=spe*a.epochs
if a.max_steps: total=min(total,a.max_steps)
WARM=max(1,round(a.warm_frac*total)); EVAL_EVERY=max(1,round(a.eval_frac*total))
def lr_at(s):
    if s<WARM: return a.lr*(s+1)/WARM
    return a.lr*0.5*(1+math.cos(math.pi*min(1.0,(s-WARM)/max(1,total-WARM))))
log("total steps %d warmup %d eval every %d lr %.1e"%(total,WARM,EVAL_EVERY,a.lr))
@torch.no_grad()
def encode(b,train_mode):
    ft,fl=feat(load_wavs(b))
    if train_mode: ft=spec(input_spec=ft,length=fl)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=(dev=="cuda")):
        o,ol=model.encoder(audio_signal=ft,length=fl)
        lg=model.head(o.transpose(1,2))
    return o.transpose(1,2).float(),ol,lg.float()          # enc [B,T,1024], lens, ctc logits [B,T,5633]
def loss_of(b,train_mode):
    enc,ol,_=encode(b,train_mode); langs=[r["lang"] for r in b]
    U=max(len(r["ids"]) for r in b); y=torch.zeros(len(b),U,dtype=torch.long); tl=torch.tensor([len(r["ids"]) for r in b])
    for i,r in enumerate(b): y[i,:len(r["ids"])]=torch.tensor(r["ids"])
    y=y.to(dev); inp=torch.cat([torch.full((len(b),1),SOS,dtype=torch.long,device=dev),y],1)
    g,_=heads.pred(inp); f=heads.je(enc); lg=heads.joint(f,g,langs)                 # [B,T,U+1,257]
    loss=rnnt_loss_fast(lg.float().log_softmax(-1),y,ol,tl).mean()        # mean over the batch of per-utterance NLL (verified equal to NeMo RNNTLoss, rnnt_loss_test.py)
    return loss/tl.float().mean(),loss
@torch.no_grad()
def evaluate(items):
    heads.eval(); ce_r=[];ce_c=[];by={}; L=0;n=0
    for b in batches(items,300,shuffle=False):
        enc,ol,lg=encode(b,False); langs=[r["lang"] for r in b]
        hy=heads.greedy(enc,ol,langs)
        lp=K.lang_logprobs(lg,langs)
        for j,r in enumerate(b):
            hr=tk(r["lang"]).decode(hy[j]); idx=torch.unique_consecutive(lp[j,:int(ol[j])].argmax(-1)).tolist(); hc=tk(r["lang"]).decode([i for i in idx if i!=256])
            cr=cer(r["text"],hr); cc=cer(r["text"],hc); ce_r.append(cr); ce_c.append(cc); by.setdefault(r["lang"],[[],[]]); by[r["lang"]][0].append(cr); by[r["lang"]][1].append(cc)
    heads.train()
    return float(np.mean(ce_r)),float(np.mean(ce_c)),{k:{"rnnt":round(float(np.mean(v[0])),4),"ctc":round(float(np.mean(v[1])),4)} for k,v in by.items()}
step=0;best=9.0;best_ok=9.0;fbase=None;ep0=0;mic0=0
if a.resume and os.path.exists(a.work+"/ckpt/last.pt"):
    c=torch.load(a.work+"/ckpt/last.pt",map_location="cpu"); heads.load_state_dict(c["heads"]); opt.load_state_dict(c["opt"]); step=c["step"]; best=c["best"]; best_ok=c["best_ok"]; fbase=c.get("fbase"); ep0=c["epoch"]; mic0=c.get("micro",0); log("RESUMED step %d"%step)
else:
    r0,c0,bl=evaluate(devs); log("BASE-HEADS dev cer rnnt %.4f ctc %.4f %s"%(r0,c0,bl)); best=r0
    fbase=evaluate(fdev)[0] if fdev else None; log("BASE-HEADS FLEURS-dev rnnt cer %s"%fbase); json.dump({"rnnt":r0,"ctc":c0,"by_lang":bl,"fleurs_rnnt":fbase},open(a.work+"/dev_base.json","w"))
heads.train(); t0=time.time(); stop=False; first_losses=[]
for ep in range(ep0,a.epochs):
    random.seed(7000+ep); bs=batches(train,a.max_sec,rng=random.Random(1000+ep)); micro=0; skip=mic0 if ep==ep0 else 0   # seeded per-epoch order (fix c)
    if skip: micro=skip; log("RESUME: skipping %d already-consumed micro-batches of epoch %d"%(skip,ep))
    opt.zero_grad(set_to_none=True)   # no stale partial-accumulation gradient across epochs
    for bi,b in enumerate(bs):
        if bi<skip: continue   # resume: micro-batches of this epoch already consumed
        if pub and a.public_frac>0:
            need=sum(r["dur"] for r in b)*a.public_frac/(1-a.public_frac); extra=[];s=0; ls=list(mix); ws=[mix[l] for l in ls]; tries=0
            while s<need and tries<300:
                r=random.choice(pubby[random.choices(ls,ws)[0]]); cand=b+extra+[r]
                if len(cand)*max(x["dur"] for x in cand)<=400: extra.append(r); s+=r["dur"]
                else: tries+=1
            b=b+extra
        ln,lraw=loss_of(b,True)
        assert torch.isfinite(ln),"non-finite RNNT loss"
        (ln/a.accum).backward(); micro+=1
        if a.smoke: first_losses.append(ln.item()); log("smoke micro %d loss/tok %.4f (batch NLL %.2f, %d utts)"%(micro,ln.item(),lraw.item(),len(b)))
        if micro%a.accum==0 or a.smoke:
            for g_ in opt.param_groups: g_["lr"]=lr_at(step)
            gn=torch.nn.utils.clip_grad_norm_(heads.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True); step+=1
            if os.path.exists(a.work+"/STOP") or os.path.exists(os.path.dirname(os.path.abspath(a.work))+"/STOP"): log("STOP file: finishing"); stop=True   # also work/STOP (what s16/s17 touch)
            if step%20==0 and not a.smoke: log("ep %d step %d/%d loss/tok %.4f gn %.2f lr %.2e %.0fs"%(ep,step,total,ln.item(),gn,lr_at(step),time.time()-t0))
            if (step%EVAL_EVERY==0 or step>=total) and not a.smoke:
                r,c,bl=evaluate(devs); fc=evaluate(fdev)[0] if fdev else None; ok_f=(fc is None or fbase is None or fc<=fbase*(1+a.fleurs_guard))
                log("EVAL step %d dev cer RNNT %.4f vs CTC %.4f %s | FLEURS rnnt %s (base-heads %s) guard_ok %s"%(step,r,c,bl,"%.4f"%fc if fc is not None else None,"%.4f"%fbase if fbase else None,ok_f))
                open(a.work+"/evals.jsonl","a").write(json.dumps({"step":step,"lr":lr_at(step),"cer":r,"ctc_cer":c,"by_lang":bl,"fleurs":fc,"ok_f":ok_f})+"\n")
                if ok_f and r<best_ok: best_ok=r; torch.save(heads.state_dict(),a.work+"/ckpt/best_ok.pt"); json.dump({"step":step,"rnnt_cer":r,"ctc_cer":c,"by_lang":bl,"fleurs":fc},open(a.work+"/best_ok.json","w")); log("NEW BEST dev RNNT cer with FLEURS guard ok")
                if r<best: best=r
                torch.save({"heads":heads.state_dict(),"opt":opt.state_dict(),"step":step,"best":best,"best_ok":best_ok,"epoch":ep,"micro":micro,"fbase":fbase},a.work+"/ckpt/last.pt.tmp"); os.replace(a.work+"/ckpt/last.pt.tmp",a.work+"/ckpt/last.pt")   # saved AFTER the best/best_ok/best_clin updates (fix b)
                if step>=total: stop=True
            if a.smoke and step>=total: stop=True
            if stop: break
    if stop: break
if a.smoke:
    ok=all(math.isfinite(x) for x in first_losses); k=max(1,len(first_losses)//4); drop=np.mean(first_losses[:k])-np.mean(first_losses[-k:])
    chk=all(torch.equal(v,model.state_dict()[n_]) for n_,v in enc_sd0.items())
    enc_frozen=all(not p.requires_grad for p in model.parameters()); log("SMOKE finite %s first-quarter mean %.4f last-quarter mean %.4f drop %.4f encoder_unchanged %s encoder_requires_grad_off %s"%(ok,np.mean(first_losses[:k]),np.mean(first_losses[-k:]),drop,chk,enc_frozen))
    json.dump({"finite":ok,"first":first_losses,"drop":float(drop),"encoder_unchanged":chk},open(a.work+"/smoke.json","w")); print("RNNT_SMOKE_OK" if ok and drop>0 and chk and enc_frozen else "RNNT_SMOKE_FAIL"); sys.exit(0)
assert all(torch.equal(v,model.state_dict()[n_]) for n_,v in enc_sd0.items()),"ENCODER CHANGED DURING RNNT TRAINING"
torch.save(heads.state_dict(),a.work+"/ckpt/final.pt"); open(a.work+"/TRAIN_DONE","w").write(json.dumps({"step":step,"total":total,"best_rnnt_cer":best,"best_ok":best_ok})); log("TRAIN_DONE step %d/%d best dev RNNT cer %.4f"%(step,total,best))
