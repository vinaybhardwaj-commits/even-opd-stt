import os,sys,json,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from tok import Tok
from model_ctc import Masks
V=json.load(open(W+"data/base/vocab.json")); LX=json.load(open(W+"data/lexicon_v1.json"))["global"]
words=[w for w,c in LX["generic"][:200]]+[w for w,c in LX["inv"][:100]]+[w for w,c in LX["brand"][:200]]
res={}
for l in ("kn","hi","te"):
    pcs=V[l][:256]; lat=[p for p in pcs if re.search(r"[A-Za-z]",p)]
    t=Tok(l,V); un=[]; 
    for w in words:
        ids=t.encode_word(w) if hasattr(t,"encode_word") else t.encode(w)
        un.append(t.unk_frac(ids) if ids else 1.0)
    res[l]={"pieces":len(pcs),"pieces_with_ascii_letters":len(lat),"example_latin_pieces":lat[:8],"latin_clinical_words_tested":len(words),"mean_unk_fraction_of_latin_clinical_words":round(sum(un)/len(un),3),"words_fully_covered":sum(1 for x in un if x==0)}
print(json.dumps(res,indent=1))
