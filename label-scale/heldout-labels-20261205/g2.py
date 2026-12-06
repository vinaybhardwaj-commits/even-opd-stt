import json,glob,os,collections
L=os.path.expanduser("~/oc/fable/labelrun-v2-20261205/")
need=set(json.load(open("need.json")))
plan=json.load(open(L+"plan.json")); print("plan",len(plan))
have={}
for f in glob.glob(L+"items_new_w*.jsonl"):
    for l in open(f):
        o=json.loads(l); have[o["consult_uid"]]=o
print("prepped",len(have))
n=[u for u in need if u in have]; print("need prepped",len(n),"with windows",sum(1 for u in n if have[u]["windows"]))
inplan={e["consult_uid"] for e in plan}
print("need inplan",len(need&inplan))
# which sets are those ids in
idx={e["consult_uid"]:i for i,e in enumerate(plan)}
print(collections.Counter(idx[u]//400+1 for u in need&inplan))
print(collections.Counter(have[u]["source"] for u in n))
print(collections.Counter(t["type"] for u in n for t in have[u]["terms"]))
print(collections.Counter((t["type"],t["role"]) for u in n for t in have[u]["terms"]))
