import json,os,collections,csv
d=json.load(open(os.path.expanduser("~/oc/fable/refute-terms-20261205/dump.json")))
us={x["u"] for x in d}
L=os.path.expanduser("~/oc/fable/labelrun-v2-20261205/labels.jsonl")
c=collections.Counter(); cs=collections.Counter(); tc=collections.Counter()
for l in open(L):
    r=json.loads(l)
    if r["consult_uid"][:6] in us and r["train_use"]=="positive" and r.get("complete"):
        c[(r["source"],r["set"])]+=1; cs[tuple(r["term_sources"])]+=1; tc[r.get("time_conflict")]+=1
print(c,cs,tc)
