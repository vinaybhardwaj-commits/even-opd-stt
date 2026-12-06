"""Learned reverse index for the Latin lock, TRAIN-ONLY: English train words -> hi/kn/te forms (ai4bharat xlit, forward) -> phonetic keys -> word.
Also a 2-fold check: index built on half A, accuracy of the full back-conversion on the forms of half B (unseen words) with vs without the learned tier."""
import sys,os,json,collections,random
sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__))+"/../"; sys.path.insert(0,HERE)
from norm import normalise as N
from tm2 import roman,ph,ph2
D=json.load(open(HERE+"work/en_xlit.json")); cnt=D["cnt"]; X=D["x"]
def build(words):
    idx=collections.defaultdict(collections.Counter)
    for w in words:
        for l,f in X[w].items():
            r=roman(f)
            if not r: continue
            k=ph(r)
            if N.wscript(f)=="Devanagari" and r.endswith("a"): k=ph(r[:-1])
            idx[k][w]+=cnt[w]
    return {k:c.most_common(1)[0][0] for k,c in idx.items()}
words=sorted(X); random.Random(5).shuffle(words); A=words[:len(words)//2]; B=words[len(words)//2:]
revA=build(A)
def back(f,rev):
    r=roman(f); 
    if N.wscript(f)=="Devanagari" and r.endswith("a"): r=r[:-1]
    k=ph(r)
    if rev and k in rev: return rev[k]
    v=N.en_vocab().get(k) or N.en_vocab2().get(ph2(k))
    return v
for name,rev in (("no_learned",None),("learned_A",revA)):
    ok=tot=0; byl=collections.Counter(); nl=collections.Counter()
    for w in B:
        for l,f in X[w].items():
            tot+=1; nl[l]+=1; g=back(f,rev); c=(g==w); ok+=c; byl[l]+=c
    print(name,"unseen-word back-conversion exact",round(ok/tot,3),{l:round(byl[l]/nl[l],3) for l in nl},"n",tot)
json.dump(build(words),open(HERE+"work/en_rev.json","w")); print("saved en_rev",len(build(words)))
