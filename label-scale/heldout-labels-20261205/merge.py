import json,csv,os,collections,sys; sys.dont_write_bytecode=True
F=os.path.expanduser("~/oc/fable/"); H=F+"heldout-labels-20261205/"
held={r["consult_uid"] for r in csv.DictReader(open(F+"nextevent-v2-20261205/heldout600.tsv"),delimiter="\t")}
new=[json.loads(l) for l in open(H+"labels.jsonl")]
newu={r["consult_uid"] for r in new}
old=[json.loads(l) for l in open(F+"labelrun-v2-20261205/labels.jsonl")]
keep=[r for r in old if r["consult_uid"] in held and r["consult_uid"] not in newu]
for r in keep: r["label_run"]="labelrun-v2"
for r in new: r["label_run"]="heldout-labels-20261205"
with open(H+"merged_labels.jsonl","w") as f:
    for r in keep+new: f.write(json.dumps(r,ensure_ascii=False)+"\n")
print("old held rows kept",len(keep),"consults",len({r["consult_uid"] for r in keep}),"| new rows",len(new),"consults",len(newu))
