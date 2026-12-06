"""GPU node. Re-decode the IndicConformer-routed segments of the held-out consults with the fine-tuned CTC model, two modes:
 nohint : greedy CTC       hint : NeMo CTC word spotter (context biasing) + merge, per-consult hint list (history words + Even lexicon), words transliterated to the segment script.
Whisper/other segments are copied unchanged from the Mini transcript (so only the IndicConformer part differs).  Output data/ft_tx/<mode>/<uid>.json in mini_tx schema.
F2: the live router's primary Indic path is RNNT (router_server.py l.1728, l.1807; only the l.1736 fallback is CTC), and this fine-tune retrains the CTC head only. So every number here is
OUR OWN CTC decode of the IndicConformer-routed segments. For a like-for-like control, --mode ctcbase decodes the UNTOUCHED base weights (data/base/base_ctc.pt) with the same CTC greedy decode
-> engine "mini_ctc_base" (the Mini's non-IC segments are copied unchanged in all modes). Fine-tune effect = ft_v2_nohint vs mini_ctc_base; router effect needs an RNNT retrain (later, separate deploy).
usage: decode_ft.py --ckpt best.pt --mode nohint|hint|both|ctcbase --out DIR"""
import os,sys,json,argparse,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np,torch,soundfile as sf
from model_ctc import IndicCTC,Feat,Masks
from tok import Tok
ap=argparse.ArgumentParser(); ap.add_argument("--ckpt",required=True); ap.add_argument("--mode",default="both"); ap.add_argument("--out",required=True)
ap.add_argument("--audio",required=True); ap.add_argument("--segs",required=True); ap.add_argument("--hints",required=True); ap.add_argument("--xlit",required=True); ap.add_argument("--limit",type=int,default=0)
ap.add_argument("--cb_weight",type=float,default=3.0); ap.add_argument("--beam_threshold",type=float,default=5.0); ap.add_argument("--tag",default="")
a=ap.parse_args(); dev=os.environ.get("DEV","cuda")
m=IndicCTC(); sd=torch.load(a.ckpt,map_location="cpu"); m.load_state_dict(sd.get("model",sd)); m.to(dev).eval(); F=Feat(dev); K=Masks(dev)
vocab=K.vocab; toks={l:Tok(l,vocab) for l in LANGS}
from nemo.collections.asr.parts.context_biasing.context_graph_ctc import ContextGraphCTC
from nemo.collections.asr.parts.context_biasing.ctc_based_word_spotter import run_word_spotter
import nemo.collections.asr.parts.context_biasing.ctc_based_word_spotter as WS
class _T:   # duck-typed asr_model for the NeMo helpers
    def __init__(s,l): s.l=l; s.vocab_list=vocab[l]
def word_ali(logprob,asr_model,token_weight=1.0,blank_idx=256):
    """word-level CTC alignment [(word,l,r,score)]. Replaces NeMo's get_ctc_word_alignment, which assumes SentencePiece pieces carry their own '▁' prefix:
    this model's vocab has a BARE '▁' piece (most words are '▁'+pieces), which NeMo's helper turns into dropped first characters."""
    voc=asr_model.vocab_list; path=np.argmax(logprob,axis=1); toks=[]; prev=None
    for i,idx in enumerate(path):
        if idx!=blank_idx:
            lp=float(logprob[i,idx])
            if idx==prev and toks: t=toks.pop(); lp+=t[2]; i=t[1]
            toks.append((voc[idx],i,lp))
        prev=idx
    words=[]; cur=None
    for piece,i,lp in toks:
        if piece.startswith("▁"):
            if cur: words.append(cur)
            cur=[piece[1:],i,i,lp+token_weight]
        else:
            if cur is None: cur=["",i,i,0.0]
            cur[0]+=piece; cur[2]=max(cur[2],i); cur[3]+=lp+token_weight
    if cur: words.append(cur)
    return [tuple(w) for w in words if w[0]]
WS.get_ctc_word_alignment=word_ali
def merge_ws(lp_np,asr_model,hyps):
    ali=word_ali(lp_np,asr_model,0.0); drop=set()
    for h in hyps:
        hi=set(range(h.start_frame,h.end_frame+1))
        for k,(w,l,r,sc) in enumerate(ali):
            wi=set(range(l,r+1))
            if wi and 100.0*len(hi&wi)/len(wi)>=30.0: drop.add(k)
    items=[(l,w) for k,(w,l,r,sc) in enumerate(ali) if k not in drop]+[(h.start_frame,h.word) for h in hyps]
    return " ".join(w for _,w in sorted(items,key=lambda x:x[0]))
shim={l:_T(l) for l in LANGS}
xl={}
for ln in open(a.xlit):
    r=json.loads(ln); xl[(r["w"],r["lang"])]=r["out"]
hints=json.load(open(a.hints))
def graph(uid,lang):
    h=hints.get(uid,{}); words=[]
    for w in h.get("history",[])+h.get("lexicon",[]):
        n=xl.get((w,lang))
        if n and len(n)>=3: words.append(n)
    g=ContextGraphCTC(blank_id=256); items=[]
    for n in sorted(set(words)):
        cand=[]
        for ids in (toks[lang].encode_word(n),toks[lang].minpiece_word(n)):       # F3: no original SPM; several valid segmentations per hint word (NeMo graph takes a list)
            if 0 not in ids and ids not in cand: cand.append(ids)
        if cand: items.append((n,cand))
    g.add_to_graph(items); return g,len(items)
modes=["nohint","hint"] if a.mode=="both" else [a.mode]
assert a.mode!="ctcbase" or os.path.basename(a.ckpt)=="base_ctc.pt","ctcbase must decode the untouched base weights (data/base/base_ctc.pt)"
ENG={"nohint":"ft_v2_nohint","hint":"ft_v2_hint","ctcbase":"mini_ctc_base"}
for md in modes: os.makedirs("%s/%s"%(a.out,md),exist_ok=True)
rows=[json.loads(l) for l in open(a.segs)]
if a.limit: rows=rows[:a.limit]
t0=time.time(); n=0
for r in rows:
    uid=r["uid"]
    if all(os.path.exists("%s/%s/%s.json"%(a.out,md,uid)) for md in modes): continue
    segs=r["segments"]; res={md:[dict(s) for s in segs] for md in modes}; G={}
    for i in r["ic_idx"]:
        s=segs[i]; l=s["lang"]; p="%s/%s/%d.flac"%(a.audio,uid,i)
        if not os.path.exists(p): continue
        x=sf.read(p,dtype="float32")[0]
        with torch.no_grad():
            ft,fl=F([x])
            with torch.autocast("cuda" if dev=="cuda" else "cpu",dtype=torch.bfloat16,enabled=(dev=="cuda")): lg,ol=m(ft,fl)
            lp=K.lang_logprobs(lg.float(),[l])[0,:int(ol[0])]
        idx=lp.argmax(-1); u=torch.unique_consecutive(idx).tolist(); plain=toks[l].decode([q for q in u if q!=256])
        for md in modes:
            if md in ("nohint","ctcbase"): txt=plain
            else:
                if l not in G: G[l]=graph(uid,l)
                g,ng=G[l]
                try:
                    lpn=lp.cpu().numpy(); hyps=run_word_spotter(lpn,g,shim[l],blank_idx=256,beam_threshold=a.beam_threshold,cb_weight=a.cb_weight)
                    txt=merge_ws(lpn,shim[l],hyps) if hyps else plain
                except Exception as e: txt=plain; print("WS_ERR",repr(e)[:160],flush=True)
            res[md][i]["text"]=txt; res[md][i]["engine"]="indicconformer-ctc-base" if md=="ctcbase" else "indicconformer-ft"
    for md in modes: json.dump({"consult_uid":uid,"engine":ENG[md]+a.tag,"audio_sec":r.get("audio_sec"),"status":"ok","segments":res[md]},open("%s/%s/%s.json"%(a.out,md,uid),"w"),ensure_ascii=False)
    n+=1
    if n%20==0: print("decoded",n,"consults %.0fs"%(time.time()-t0),flush=True)
print("DECODE_DONE",n,flush=True)
