import sys,os,json,math,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cal_eval import *
def wil(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); a=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return ((c-a)/d,(c+a)/d)
S=[sv_for(it,True,True) for it in items]; pred=[decide(sv) for sv in S]; truth=[it["id"] in yes for it in items]
def pr(sel):
    idx=[i for i in range(len(items)) if sel(items[i])]
    tp=sum(pred[i] and truth[i] for i in idx); fp=sum(pred[i] and not truth[i] for i in idx); fn=sum((not pred[i]) and truth[i] for i in idx)
    return {"n":len(idx),"TP":tp,"FP":fp,"FN":fn,"precision":round(tp/max(1,tp+fp),3),"precision_ci95":[round(x,3) for x in wil(tp,tp+fp)],"recall":round(tp/max(1,tp+fn),3),"recall_ci95":[round(x,3) for x in wil(tp,tp+fn)]}
m={"params":PARAMS,"calibration_consults":len({it["uid"] for it in items}),"windows":len(items),"hand_labelled_present":sum(truth),
   "all":pr(lambda it:True),"pos_windows":pr(lambda it:it["kind"]=="pos"),"neg_windows":pr(lambda it:it["kind"]!="pos"),
   "note":"truth = hand reading of Saaras text in the window (term, heard_as or generic present); grid of 5x4 thresholds searched on this same set; labeller = Sonnet 5.5, not a clinician; items with no loose candidate treated as absent"}
json.dump(m,open("cal_metrics.json","w"),indent=1); print(json.dumps(m,indent=1))
with open("calibration_set.jsonl","w") as f:
    for it,p,t in zip(items,pred,truth): f.write(json.dumps({"id":it["id"],"consult_uid":it["uid"],"kind":it["kind"],"type":it["type"],"term":it["term"],"window":[it["lo"],it["hi"]],"hand_present":t,"matcher":bool(p)})+"\n")
for it in items: it.pop("cands",None); it.pop("variants",None); it.pop("sv",None)
json.dump(items,open("cal_items.json","w"))
