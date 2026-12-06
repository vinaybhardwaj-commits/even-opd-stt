import json,collections,csv,os
H=os.path.expanduser("~/oc/fable/heldout-labels-20261205/"); F=os.path.expanduser("~/oc/fable/")
new=[json.loads(l) for l in open(H+"labels.jsonl")]
bycu=collections.defaultdict(list)
for r in new: bycu[r["consult_uid"]].append(r)
comp={u for u,v in bycu.items() if v[0]["complete"]}; can={u for u in comp if bycu[u][0]["canary_hit"]}; tb={u for u in comp if bycu[u][0]["tiebreak_used"]}
print("targets",len(bycu),"complete",len(comp),"incomplete(no window)",len(bycu)-len(comp),"canary",len(can),"rate %.3f"%(len(can)/len(comp)),"tiebreak",len(tb),"rate %.3f"%(len(tb)/len(comp)))
print("by source of ids: reused o* complete",sum(1 for u in comp if bycu[u][0]["item"][0]=="o"),"h* complete",sum(1 for u in comp if bycu[u][0]["item"][0]=="h"))
print("canary rate o*:",sum(1 for u in can if bycu[u][0]["item"][0]=="o"),"/",sum(1 for u in comp if bycu[u][0]["item"][0]=="o"),"h*:",sum(1 for u in can if bycu[u][0]["item"][0]=="h"),"/",sum(1 for u in comp if bycu[u][0]["item"][0]=="h"))
clean=[r for u in comp-can for r in bycu[u]]
print("clean consults",len(comp-can))
print("train_use (clean complete):",dict(collections.Counter(r["train_use"] for r in clean)))
print("positives by type:",dict(collections.Counter(r["type"] for r in clean if r["train_use"]=="positive")))
print("negatives by type (neg+neg_conf):",dict(collections.Counter(r["type"] for r in clean if r["train_use"] in("negative","negative_confirmed"))))
print("signed-term yes-rate by type (positive / (positive+negative_confirmed+unsure/etc)):")
for t in ("drug","dx","test","proc"):
    s=[r for r in clean if r["role"]=="signed" and r["type"]==t]; p=sum(1 for r in s if r["train_use"]=="positive")
    print(" ",t,"signed terms",len(s),"positive",p)
dc=[r for u in comp for r in bycu[u] if r["role"]=="decoy"]
print("canary hit decoy type:",dict(collections.Counter(r["type"] for u in can for r in bycu[u] if r["role"]=="decoy" and any(r[m+"_spoken"]=="yes" for m in("hydrogen","neon","carbon")))))
# v2 old_eta canary rate
old=collections.defaultdict(list)
for l in open(F+"labelrun-v2-20261205/labels.jsonl"):
    r=json.loads(l)
    if r["complete"]: old[r["consult_uid"]].append(r)
for src in ("old_eta","prod_scribe","prod_scribe_extra"):
    us=[u for u,v in old.items() if v[0]["source"]==src]; c=sum(1 for u in us if old[u][0]["canary_hit"]); print("v2",src,"complete",len(us),"canary",c,"%.3f"%(c/max(1,len(us))))
us=list(old); c=sum(1 for u in us if old[u][0]["canary_hit"]); print("v2 all",len(us),c,"%.3f"%(c/len(us)))
# spend
sp=collections.defaultdict(lambda:[0,0.0,0.0,0,0])
for l in open(H+"spend.jsonl"):
    o=json.loads(l); a=sp[o["stage"]]; a[0]+=1; a[1]+=o["inr"]; a[2]+=o["inr_if_standard_price"]; a[3]+=o["in_tok"]; a[4]+=o["out_tok"]
for k,v in sp.items(): print("spend",k,"windows",v[0],"INR %.0f"%v[1],"std INR %.0f"%v[2],"in_tok",v[3],"out_tok",v[4])
print("TOTAL INR %.0f"%sum(v[1] for v in sp.values()),"if standard %.0f"%sum(v[2] for v in sp.values()))
