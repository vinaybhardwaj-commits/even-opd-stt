import json,csv,collections,os
F=os.path.expanduser("~/oc/fable/")
L=F+"labelrun-v2-20261205/"
held={r["consult_uid"]:r for r in csv.DictReader(open(F+"nextevent-v2-20261205/heldout600.tsv"),delimiter="\t")}
dec={json.loads(l)["uid"] for l in open(F+"sttft-v2-20261205/data/decode_segs.jsonl")}
print("held",len(held),"decoded",len(dec),"decoded&held",len(dec&set(held)))
labs=collections.defaultdict(list)
for l in open(L+"labels.jsonl"):
    r=json.loads(l)
    if r["consult_uid"] in held: labs[r["consult_uid"]].append(r)
comp={u for u,v in labs.items() if v[0]["complete"]}
canary={u for u in comp if v[0]["canary_hit"]} if False else {u for u in comp if labs[u][0]["canary_hit"]}
print("held in labels",len(labs),"complete",len(comp),"complete canary",len(canary),"complete clean",len(comp-canary))
plan={e["consult_uid"]:e for e in json.load(open(L+"plan.json"))}
LO=json.load(open(L+"linked_old.json"))["items"]
need=sorted(dec&set(held)-comp)
print("need (no complete labels)",len(need))
c=collections.Counter()
for u in need:
    c["inlabels_incomplete" if u in labs else "notinlabels"]+=1
    c["inplan" if u in plan else "notinplan"]+=1
    c["linked_old" if u in LO else "notlinked"]+=1
    h=held[u]; c["rx_uid_present" if h["rx_uid"] else "no_rx_uid"]+=1
    if u in LO: c["lo_nsigned>0" if LO[u]["n_signed"] else "lo_nsigned0"]+=1
    if float(h["minutes"])<2: c["lt2min"]+=1
print(c)
print("clean positives in existing", sum(1 for u in comp-canary for r in labs[u] if r["train_use"]=="positive"))
json.dump(need,open("need.json","w"))
