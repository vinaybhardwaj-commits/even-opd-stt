import os,sys
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/"); sys.path.insert(0,W+"scripts")
src=open(W+"scripts/term_metrics.py").read(); src=src[:src.index("res={}")]
g={"__file__":W+"scripts/term_metrics.py","__name__":"tm"}; exec(compile(src,"tm","exec"),g)
labs,found,W_,common,load=g["labs"],g["found"],g["W_"],g["common"],g["load"]
import json
n=0
for u in common:
    for r in labs[u]:
        if r["train_use"]!="positive": continue
        a=found(r["term"],W_["saaras"][u],r["t_sec"]-20,r["t_sec"]+20); b=found(r["term"],W_["ft_v2_nohint"][u],r["t_sec"]-20,r["t_sec"]+20)
        if a and not b:
            raw=json.load(open(W+"data/ft_tx/nohint/%s.json"%u))["segments"]
            near=[s for s in raw if s["start"]<=r["t_sec"]+12 and s["end"]>=r["t_sec"]-12]
            print("TERM",r["term"],"t",r["t_sec"]); 
            for s in near[:3]: print("  ft",s.get("lang"),round(s["start"]),s.get("text","")[:160])
            print("  ftroman"," ".join(w for t,w in W_["ft_v2_nohint"][u] if abs(t-r["t_sec"])<12)[:200])
            n+=1
        if n>=4: sys.exit()
