"""Target tokenizer (F3, coordinator decision): the original SentencePiece models are NOT available (public package ships only vocab.json; per-language .nemo gated), so each target
string is segmented the way the BASE model itself scores best:
  lattice(text, lp): enumerate EVERY valid segmentation of the string "▁w1▁w2..." into the 256 vocab.json pieces (pieces never cross a word start: no piece has an inner '▁') as one
  token graph and run CTC Viterbi over it with the base model's log-probs lp [T,257] (blank=256); the best path's token sequence is the target. Exact DP, not beam-limited (about 0.1-0.3 s per utterance on CPU).
  Fallback only where no path exists (target needs more frames than the audio has, or a character no piece covers): greedy longest-match, counted in Tok.stats['fallback_greedy'].
Text-only helpers (no audio): greedy longest-match (encode / encode_word) and min-piece Viterbi (minpiece_word), used for hint words in decode_ft and as the logged fallback.
If data/spm/<lang>.model (the original SentencePiece model) is ever supplied it is used for text-only encoding, asserted against vocab.json; the lattice remains the training-target method."""
import json,os,sys,collections,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
BLANK=256; NEG=-1e30
class Tok:
    def __init__(self,lang,vocab=None):
        v=vocab or json.load(open(HF_SNAP+"/assets/vocab.json")); self.lang=lang; self.pieces=v[lang][:256]; self.sp=None; self.stats=collections.Counter()
        self.p2i={p:i for i,p in enumerate(self.pieces) if p not in ("<unk>","")}
        self.maxlen=max(len(p) for p in self.p2i)
        spm=W+"data/spm/%s.model"%lang
        if os.path.exists(spm):
            import sentencepiece as sp_; self.sp=sp_.SentencePieceProcessor(model_file=spm)
            assert [self.sp.id_to_piece(i) for i in range(256)]==self.pieces,"data/spm/%s.model differs from vocab.json"%lang
    # ---------- text-only
    def greedy_string(self,s):
        out=[];p=0;n=len(s)
        while p<n:
            for l in range(min(self.maxlen,n-p),0,-1):
                k=self.p2i.get(s[p:p+l])
                if k is not None: out.append(k); p+=l; break
            else: out.append(0); p+=1                                   # unk char
        return out
    def encode_word(self,w):
        if self.sp is not None: return self.sp.encode(w,out_type=int)
        return self.greedy_string("▁"+w)
    def encode(self,text):
        if self.sp is not None: return self.sp.encode(text,out_type=int)
        ids=[]
        for w in text.split(): ids+=self.greedy_string("▁"+w)
        return ids
    def minpiece_word(self,w):
        s="▁"+w; n=len(s); INF=10**9; best=[INF]*(n+1); bp=[None]*(n+1); best[0]=0
        for i in range(n):
            if best[i]>=INF: continue
            for j in range(i+1,min(n,i+self.maxlen)+1):
                k=self.p2i.get(s[i:j])
                if k is not None and best[i]+1<best[j]: best[j]=best[i]+1; bp[j]=(i,k)
            if best[i]+50<best[i+1]: best[i+1]=best[i]+50; bp[i+1]=(i,0)
        out=[];k=n
        while k>0: i,t=bp[k]; out.append(t); k=i
        return out[::-1]
    def unk_frac(self,ids): return sum(1 for i in ids if i==0)/max(1,len(ids))
    def decode(self,ids): return "".join(self.pieces[i] for i in ids if i<256).replace("▁"," ").strip()
    def word_groups(self,ids):
        """-> [(word_text, tuple(token ids))]; a word starts at every piece that starts with '▁' (incl. the bare '▁' piece)"""
        g=[]
        for i in ids:
            if i>=256: continue
            if self.pieces[i].startswith("▁") or not g: g.append([[],[]])
            g[-1][0].append(self.pieces[i]); g[-1][1].append(i)
        return [("".join(p).replace("▁",""),tuple(t)) for p,t in g]
    # ---------- audio-aware: CTC Viterbi over the segmentation lattice
    def lattice(self,text,lp):
        """text: target (words separated by spaces); lp: np.float64 [T,257] log-probs of the base model for the language. -> (ids, info)"""
        t0=time.time(); words=text.split(); s="".join("▁"+w for w in words); N=len(s); T=lp.shape[0]
        ed=[[] for _ in range(N)]
        for p in range(N):
            for l in range(1,min(self.maxlen,N-p)+1):
                k=self.p2i.get(s[p:p+l])
                if k is not None: ed[p].append((p+l,k))
        fw=[False]*(N+1); fw[0]=True
        for p in range(N):
            if fw[p]:
                for q,k in ed[p]: fw[q]=True
        bw=[False]*(N+1); bw[N]=True
        for p in range(N-1,-1,-1): bw[p]=any(bw[q] for q,k in ed[p])
        info={"fallback":False,"n_words":len(words)}
        if not (fw[N] and N>0): return self._fallback(text,info,"uncoverable")
        ed=[[(q,k) for q,k in ed[p] if bw[q]] if (fw[p] and bw[p]) else [] for p in range(N)]
        # states: ('B',p) after blank / start ; (p,k) after token k ended at p
        sid={}; 
        def S(key):
            if key not in sid: sid[key]=len(sid)
            return sid[key]
        S(("B",0)); emit=[]
        for p in range(N):
            for q,k in ed[p]: S(("B",p)); S((q,k)); emit.append((p,q,k))
        S(("B",N))
        for p in range(N+1): 
            if ("B",p) not in sid and any(q==p for _,q,_ in emit): S(("B",p))
        keys=list(sid); src=[];dst=[];tok=[];rep=[]
        by_p=collections.defaultdict(list)
        for key,i in sid.items(): by_p[0 if key==("B",0) else (key[1] if key[0]=="B" else key[0])].append((key,i))
        for key,i in sid.items():
            if key[0]=="B": src.append(i);dst.append(i);tok.append(BLANK);rep.append(False)
            else:
                p,k=key; b=sid.get(("B",p))
                if b is not None: src.append(i);dst.append(b);tok.append(BLANK);rep.append(False)
                src.append(i);dst.append(i);tok.append(k);rep.append(True)
        for p,q,k in emit:
            for key,i in by_p[p]:
                if key[0]!="B" and key[1]==k: continue
                src.append(i);dst.append(sid[(q,k)]);tok.append(k);rep.append(False)
        S_=len(sid); src=np.array(src);dst=np.array(dst);tok=np.array(tok);rep=np.array(rep)
        o=np.argsort(dst,kind="stable"); src,dst,tok,rep=src[o],dst[o],tok[o],rep[o]
        starts=np.r_[0,np.flatnonzero(np.diff(dst))+1]
        if len(starts)!=S_: return self._fallback(text,info,"graph")
        alpha=np.full(S_,NEG); alpha[sid[("B",0)]]=0.0; bp=np.zeros((T,S_),dtype=np.int32)
        for t in range(T):
            val=alpha[src]+lp[t,tok]; mx=np.maximum.reduceat(val,starts)
            hit=np.flatnonzero(val==mx[dst]); u,first=np.unique(dst[hit],return_index=True); bp[t,u]=hit[first]; alpha=np.maximum(mx,NEG)
        fin=[i for key,i in sid.items() if (key[0]=="B" and key[1]==N) or (key[0]!="B" and key[0]==N)]
        if not fin: return self._fallback(text,info,"nofinal")
        best=max(fin,key=lambda i:alpha[i])
        if alpha[best]<=NEG/2: return self._fallback(text,info,"too_few_frames")
        out=[]; st=best
        for t in range(T-1,-1,-1):
            e=bp[t,st]
            if tok[e]!=BLANK and not rep[e]: out.append(int(tok[e]))
            st=src[e]
        out=out[::-1]; assert self.decode(out).replace(" ","")==text.replace(" ",""),"lattice path does not spell the target"
        info.update({"logp":float(alpha[best]),"states":S_,"edges":len(src),"secs":time.time()-t0}); self.stats["lattice_ok"]+=1
        return out,info
    def _fallback(self,text,info,why):
        self.stats["fallback_greedy"]+=1; self.stats["fallback_"+why]+=1; info.update({"fallback":True,"why":why}); return self.encode(text),info
