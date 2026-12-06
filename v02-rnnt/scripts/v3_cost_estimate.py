"""Label cost estimate for the newly added consults (D4 gate: proceed only if < INR 15000).
Per-window prices measured from the real spend of the heldout-labels run (Hydrogen + Neon on every window, Carbon on the disagreement consults) and labelrun-v2.
A: windows already prepped in labelrun-v2 items; only windows with no ok h / n record (and Carbon where h,n disagree) cost anything.
B/C: windows estimated from the linked-Rx minutes (speech share 0.75 measured on the held-out items, <=585 s per window)."""
import os,sys,json,glob,collections,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
U=json.load(open(W+"data/universe.json")); LO=json.load(open(LAB0+"linked_old.json"))["items"]
# measured per-window cost (INR) by stage from both runs
def spend(p):
    c=collections.defaultdict(lambda:[0,0.0,0,0])
    for l in open(p):
        o=json.loads(l); x=c[o["stage"]]; x[0]+=1; x[1]+=o["inr"]; x[2]+=o["in_tok"]; x[3]+=o["out_tok"]
    return c
S={}
for p in (HO_LAB+"spend.jsonl",LAB0+"spend.jsonl"):
    for st,x in spend(p).items():
        a=S.setdefault(st,[0,0.0,0,0]); [a.__setitem__(i,a[i]+x[i]) for i in range(4)]
per={st:S[st][1]/S[st][0] for st in S}; print("measured INR per window by stage",{k:round(v,3) for k,v in per.items()},"windows",{k:S[k][0] for k in S})
hs=spend(HO_LAB+"spend.jsonl"); carb_share=hs["c"][0]/hs["h"][0]; print("heldout carbon windows per h window %.2f"%carb_share)
# A: existing items
A={u for u,c in U.items() if c["cat"]=="A"}
items={}; 
for f in glob.glob(LAB0+"items_o*.json"):
    for it in json.load(open(f))["items"]: items[it["consult_uid"]]=(os.path.basename(f)[6:-5],it)
miss=collections.Counter(); nA=0; wins=0
rec={}
for st in "hnc":
    for f in glob.glob(LAB0+"win_o*_%s.jsonl"%st):
        S_=os.path.basename(f)[4:-8]
        for l in open(f):
            o=json.loads(l)
            if o["ok"]: rec[(st,o["item"],o["w"])]=1
for u in A:
    if u not in items: miss["A_not_in_items"]+=1; continue
    s,it=items[u]; nA+=1; wins+=len(it["windows"])
    for wi,w in enumerate(it["windows"]):
        for st in "hn":
            if (st,it["id"],wi) not in rec: miss[st]+=1
estA={"consults":nA,"windows":wins,"missing_h":miss["h"],"missing_n":miss["n"]}
costA=miss["h"]*per["h"]+miss["n"]*per["n"]
# Carbon for A: assume the measured disagreement share on the windows that will be (re)run + existing c missing: use carb_share*total A windows not already carbon-complete
costA_c=carb_share*wins*per["c"]*0.5     # half of A's windows already carry h+n results, so ~half the Carbon is already paid or not needed; conservative middle
# B/C
PN=json.load(open(W+"labeler/plan_new.json")); bc=[dict(consult_uid=e["consult_uid"]) for e in PN]; LOm={e["consult_uid"]:e["minutes"] for e in PN}
nw=0
for c in bc:
    m=LOm[c["consult_uid"]]; nw+=max(1,math.ceil(0.75*m*60/585))
costBC=nw*(per["h"]+per["n"]+carb_share*per["c"])
tot=costA+costA_c+costBC
rep=dict(A=estA,A_cost_hn=round(costA),A_cost_carbon_est=round(costA_c),BC_consults_labelable=len(bc),BC_not_labelable=sum(1 for u,c in U.items() if c["cat"] in ("B","C"))-len(bc),BC_hours_audio=round(sum(LOm.values())/60,1),BC_windows_est=nw,BC_cost=round(costBC),total_inr=round(tot),total_with_1_3x_margin=round(tot*1.3),gate_inr=15000,gate_pass=tot*1.3<15000)
json.dump(rep,open(W+"data/label_cost_estimate.json","w"),indent=1); print(json.dumps(rep,indent=1))
