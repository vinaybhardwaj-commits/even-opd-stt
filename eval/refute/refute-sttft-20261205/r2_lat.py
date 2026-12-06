import os,sys,json,itertools
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-20261205/scripts"))
from common import *; from model_ctc import IndicCTC,Feat,Masks; from tok import Tok
import numpy as np,torch,soundfile as sf
torch.set_num_threads(4)
rows=[json.loads(l) for l in open(W+"data/train.jsonl")]
K=Masks("cpu"); toks={l:Tok(l,K.vocab) for l in ("kn","hi","te")}
def segs_word(tk,w):
    s="▁"+w; out=[]
    def rec(p,acc):
        if len(out)>200: return
        if p==len(s): out.append(list(acc)); return
        for l in range(1,min(tk.maxlen,len(s)-p)+1):
            k=tk.p2i.get(s[p:p+l])
            if k is not None: acc.append(k); rec(p+l,acc); acc.pop()
    rec(0,[]); return out
def ncomb(tk,text):
    n=1
    for w in text.split(): n*=max(1,len(segs_word(tk,w)))
    return n
pick={}
for r in sorted(rows,key=lambda r:r["dur"]):
    l=r["lang"]
    if l in pick or len(r["text"].split())<2: continue
    c=ncomb(toks[l],r["text"])
    if 4<=c<=3000: pick[l]=(r,c)
def vit(lp,ids,B=256):
    ext=[B]
    for i in ids: ext+=[i,B]
    S=len(ext); T=lp.shape[0]; a=np.full(S,-1e30); a[0]=lp[0,ext[0]]; a[1]=lp[0,ext[1]]
    ext=np.array(ext); skip=np.zeros(S,bool)
    for s in range(2,S): skip[s]= ext[s]!=B and ext[s]!=ext[s-2]
    for t in range(1,T):
        b=a.copy(); b[1:]=np.maximum(b[1:],a[:-1]); b[2:]=np.where(skip[2:],np.maximum(b[2:],a[:-2]),b[2:]); a=b+lp[t,ext]
    return max(a[-1],a[-2])
M=IndicCTC(); M.load_state_dict(torch.load(W+"data/base/base_ctc.pt",map_location="cpu")); M.eval(); F=Feat("cpu")
for l,(r,c) in pick.items():
    tk=toks[l]; wav=sf.read(r["path"],dtype="float32")[0]
    with torch.no_grad(): ft,fl=F([wav]); lg,ol=M(ft,fl); lp=K.lang_logprobs(lg,[l])[0,:int(ol[0])].double().numpy()
    ids,info=tk.lattice(r["text"],lp)
    per=[segs_word(tk,w) for w in r["text"].split()]
    best=None
    for combo in itertools.product(*per):
        q=[x for w in combo for x in w]; v=vit(lp,q)
        if best is None or v>best[0]: best=(v,q)
    print(l,"dur %.1f words %d segmentations %d"%(r["dur"],len(r["text"].split()),c),"| lattice logp %.4f brute-force best %.4f"%(info.get("logp",float("nan")),best[0]),
          "| same ids",ids==best[1],"| stored train.jsonl ids == lattice",r.get("ids")==ids,"| fallback",info["fallback"],"| spells target",tk.decode(ids).replace(" ","")==r["text"].replace(" ",""),flush=True)
print("LAT_DONE")
