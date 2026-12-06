import json,os,sys,csv
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/");NV1=os.path.expanduser("~/oc/fable/nextevent-20261205/");NV2=os.path.expanduser("~/oc/fable/nextevent-v2-20261205/")
H={r["consult_uid"]:r for r in csv.DictReader(open(NV2+"heldout600.tsv"),delimiter="\t")}
d=json.load(open(os.path.expanduser("~/oc/fable/refute-terms-20261205/dump.json")))
uids={u[:6]:u for u in H}
seg0=json.load(open(W+"data/ft_tx/nohint/%s.json"%uids[d[0]["u"]]))
print("FTKEYS",list(seg0.keys()),seg0["segments"][0].keys() if seg0["segments"] else None)
for i in map(int,sys.argv[1].split(",")):
    r=d[i]; u=uids[r["u"]]; t=r["t"]
    print("=== #%d %s t=%.0f lang=%s"%(i,r["term"],t,r["lang"]))
    for e,p in (("ft_no",W+"data/ft_tx/nohint/%s.json"),("ft_hi",W+"data/ft_tx/hint/%s.json"),("mini",NV1+"mini_tx/%s.json")):
        for s in json.load(open(p%u))["segments"]:
            if s["start"]<=t+8 and s["end"]>=t-12: print("  %s %s %.0f-%.0f %s"%(e,s.get("lang"),s["start"],s["end"],{k:v for k,v in s.items() if k not in("start","end","lang","text","words")} ,), (s.get("text") or "")[:220])
    tx=json.load(open(H[u]["saaras_path"]))
    for s in tx["segments"]:
        x=s.get("extras",{}); a=x.get("clip_t0_s")
        if a is not None and a<=t+8 and x["clip_t1_s"]>=t-12: print("  saaras %s %.0f-%.0f"%(s.get("lang"),a,x["clip_t1_s"]),s["text"][:220])
