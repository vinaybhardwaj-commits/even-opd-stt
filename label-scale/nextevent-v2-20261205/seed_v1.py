import json,os,shutil
V="/home/eta/oc/fable/nextevent-v2-20261205/"; V1="/home/eta/oc/fable/nextevent-20261205/"
v1={c["consult_uid"]:c for c in json.load(open(V1+"heldout_full.json"))}
n=0
for c in json.load(open(V+"heldout_full.json")):
    u=c["consult_uid"]
    if u not in v1: continue
    for e in ("floor","ceiling","saaras"):
        if e=="saaras" and v1[u]["saaras"]!=c["saaras"]: continue
        s=V1+"outputs/%s/%s.json"%(e,u)
        if not os.path.exists(s): continue
        d=json.load(open(s))
        if not d.get("ok"): continue
        os.makedirs(V+"outputs/%s/run1"%e,exist_ok=True)
        json.dump(dict(consult_uid=u,engine=e,run=1,model=d["model"],ok=True,parsed=d["parsed"],usage=d["usage"],secs=d["secs"],seeded_from_v1=True),open(V+"outputs/%s/run1/%s.json"%(e,u),"w")); n+=1
print("seeded",n)
