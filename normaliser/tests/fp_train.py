"""False-positive audit on TRAIN text (no heldout): substitutions per 1k words and top src->dst pairs."""
import sys,json,random,collections,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); sys.dont_write_bytecode=True
from norm import normalise as N
F=os.path.expanduser("~/oc/fable/")
random.seed(3)
U=[json.loads(l) for l in open(F+"sttft-v2-20261205/data/train.jsonl")]
E=[json.loads(l) for l in open(F+"whisperft-20261206/data/train_final.jsonl")]
for name,rows,lang in (("indic_train",random.sample(U,2500),None),("en_train",random.sample(E,2500),"en")):
    log=[];nw=0
    for r in rows:
        l=lang or r["lang"]; nw+=len(r["text"].split()); N.apply(r["text"],lang=l,seg_lang=("en" if lang=="en" else None),lock=False,norm=True,log=log)
    c=collections.Counter((x["src"],x["dst"],x["rule"]) for x in log)
    print(name,"words",nw,"subs",len(log),"per1k",round(1000*len(log)/nw,2))
    for k,v in c.most_common(40): print("  ",v,k)
