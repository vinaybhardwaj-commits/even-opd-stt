#!/usr/bin/env python3
"""Exp1: lexicon correction of plain v05B transcripts with each consult's PRIOR-history hints. usage: exp1.py tune|apply"""
import sys,os,re,json,csv,unicodedata,collections
sys.dont_write_bytecode=True
R='/home/eta/oc/fable/v05-20261206/'; sys.path.insert(0,R+'rxfix/work')
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from aksharamukha import transliterate as T
import cands; core,cl=cands.core,cands.cl
TX=R+'recipe/out/modal/eval_v05Beval_best/ft_tx/'
HINT={}
for l in open(R+'rxfix/work/context/hints_frozen.jsonl'):
    r=json.loads(l); HINT[r['consult_uid']]=r
SC=[('Kannada','kn'),('Devanagari','hi'),('Telugu','te')]
def script_of(w):
    for ch in w:
        o=ord(ch)
        if 0x0C80<=o<=0x0CFF: return 'Kannada'
        if 0x0900<=o<=0x097F: return 'Devanagari'
        if 0x0C00<=o<=0x0C7F: return 'Telugu'
    return None
_tc={}
def latin(w):
    if w in _tc: return _tc[w]
    s=script_of(w); x=w
    if s: x=T.process(s,'ISO',w)
    x=unicodedata.normalize('NFKD',x); x=''.join(c for c in x if not unicodedata.combining(c)).lower()
    x=re.sub('[^a-z]','',x); _tc[w]=x; return x
from functools import lru_cache
@lru_cache(None)
def phon(x):
    x=x.lower()
    for a,b in (('ph','f'),('ck','k'),('kh','k'),('gh','g'),('bh','b'),('dh','d'),('th','t'),('sh','s'),('ch','c'),('x','ks'),('q','k'),('w','v'),('z','j'),('y','i')): x=x.replace(a,b)
    x=re.sub('c(?=[eiy])','s',x); x=x.replace('c','k')
    x=re.sub('(.)\\1+',r'\1',x); return x
@lru_cache(None)
def skel(x): return x[:1]+re.sub('[aeiou]','',x[1:])
@lru_cache(None)
def sim(a,b):
    pa,pb=phon(a),phon(b)
    s1=Levenshtein.normalized_similarity(pa,pb); s2=Levenshtein.normalized_similarity(skel(pa),skel(pb))
    return max(s1,0.5*s1+0.5*s2) if min(len(pa),len(pb))>=4 else s1
def items(u):
    """candidate (spelling words, kind) from hint forms + decoys; only <=3 words, key>=5 chars"""
    H=HINT[u]; out={}
    for it in H['hint_items']:
        for f in it['forms']:
            f=f.strip()
            if 0<len(f.split())<=3 and len(f.replace(' ',''))>=5: out[f]=it['kind']
    for d in H.get('decoys',[]):
        f=d if isinstance(d,str) else d.get('form',str(d))
        if f and len(f.split())<=3 and len(f.replace(' ',''))>=5: out[f]='decoy'
    return out
COMMON=set()  # filled lazily: don't rewrite words that are already hint-exact
def correct(u,text,thr,log):
    it=items(u); words=text.split(' '); out=[]; i=0; n=len(words)
    nw={f:len(f.split()) for f in it}; fk={f:f.replace(' ','') for f in it}
    while i<n:
        best=None
        for L in (3,2,1):
            if i+L>n: continue
            cw=[re.sub(r'^\W+|\W+$','',w) for w in words[i:i+L]]
            if not all(cw): continue
            if ' '.join(x.lower() for x in cw) in it: best=('exact',L); break
            key=''.join(latin(w) for w in cw)
            if len(key)<4: continue
            for f in it:
                if nw[f]!=L: continue
                s=sim(key,fk[f])
                if s>=thr and (best is None or s>best[0]): best=(s,L,f)
        if best and best[0]=='exact': out.extend(words[i:i+best[1]]); i+=best[1]
        elif best:
            s,L,f=best; pre=re.match(r'^\W*',words[i]).group(); suf=re.search(r'\W*$',words[i+L-1]).group()
            out.append(pre+f+suf); log.append((u,' '.join(words[i:i+L]),f,it[f],round(s,3))); i+=L
        else: out.append(words[i]); i+=1
    return ' '.join(out)
def run(uids,thr,outdir=None):
    log=[]
    for u in uids:
        d=json.load(open(TX+u+'.json')); 
        for s in d['segments']: s['text']=correct(u,s['text'],thr,log)
        if outdir: os.makedirs(outdir,exist_ok=True); json.dump(d,open(outdir+'/'+u+'.json','w'),ensure_ascii=False)
    return log
if __name__=='__main__':
    pass
