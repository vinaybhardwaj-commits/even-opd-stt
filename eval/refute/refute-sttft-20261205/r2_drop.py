import os,sys,json,collections
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-20261205/scripts")); from common import *
LAB=os.path.expanduser("~/oc/fable/labelrun-v2-20261205/")
U={json.loads(l)["id"]:json.loads(l) for l in open(W+"data/utts.jsonl")}
A=[json.loads(l) for l in open(W+"data/align_scores.jsonl")]
labs=collections.defaultdict(list)
for l in open(LAB+"labels.jsonl"):
    r=json.loads(l)
    if r.get("train_use")=="positive" and r.get("t_sec") is not None: labs[r["consult_uid"]].append(r["t_sec"])
def dropped(a): return a["nll_per_tok"]>5.0 or a["base_cer"]>0.85 or not (1.0<=a["tok_rate"]<=11.5)
c=collections.Counter()
for a in A:
    u=U[a["id"]]; cl=any(u["t0"]-0.5<=t<=u["t1"]+0.5 for t in labs[a["uid"]]); num=bool(u.get("had_digit") or u.get("spelled") or u.get("num"))
    corr=bool(u.get("text_pre")); d=dropped(a)
    for k,v in (("all",True),("clinical_label_seg",cl),("corrected",corr)):
        if v: c[k+"_n"]+=1; c[k+"_dropped"]+=int(d)
print(dict(c)); print("utt keys",sorted(U[A[0]["id"]].keys()))
nU=len(U); nc=sum(1 for u in U.values() if u.get("text_pre")); print("utts total",nU,"with correction",nc)
