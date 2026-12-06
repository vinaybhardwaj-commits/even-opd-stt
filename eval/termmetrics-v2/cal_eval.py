import sys,os,json,itertools,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from tm2 import *
items=json.load(open("cal_items.json"))
yes=set()
for f in ("yes_a.txt","yes_b.txt","yes_c.txt","yes_d.txt"):
    if os.path.exists(f): yes|={"c%03d"%int(x) for x in open(f).read().split()}
idx={json.loads(l)["consult_uid"]:json.loads(l) for l in open(SW+"data/index.jsonl")}
WD={}
def wd(u):
    if u not in WD: WD[u]=Words(hyp_words(saaras_segs(idx[u]["saaras"])))
    return WD[u]
def sv_for(it,alias,heard):
    row={"term":it["term"],"heard_as":it["heard_as"],"aliases":it["aliases"]}
    return score_variants(variants(row,alias,heard),wd(it["uid"]),it["lo"],it["hi"])
if __name__=="__main__":
    combos={"term+heard+alias":(True,True),"term+heard":(False,True),"term+alias":(True,False),"term only":(False,False)}
    S={k:[sv_for(it,*v) for it in items] for k,v in combos.items()}
    json.dump(S,open("cal_scores.json","w"))
    truth=[it["id"] in yes for it in items]
    print("truth yes",sum(truth),"of",len(items), collections.Counter((it["kind"],t) for it,t in zip(items,truth)))
    for k in combos:
        for T1,T2 in itertools.product((76,80,84,88,92),(86,90,94,100)):
            P={"T1":T1,"T2":T2,"short":5}
            pred=[decide(sv,P) for sv in S[k]]
            tp=sum(p and t for p,t in zip(pred,truth)); fp=sum(p and not t for p,t in zip(pred,truth)); fn=sum((not p) and t for p,t in zip(pred,truth))
            print("%-18s T1=%d T2=%d  TP=%d FP=%d FN=%d  prec=%.3f rec=%.3f"%(k,T1,T2,tp,fp,fn,tp/max(1,tp+fp),tp/max(1,tp+fn)))
