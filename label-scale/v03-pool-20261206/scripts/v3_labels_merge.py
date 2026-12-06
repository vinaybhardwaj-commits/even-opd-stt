"""v0.2: merge the labeller output for the newly added consults into labels_v3/ (old labelrun-v2 rows for every other consult stay as they were).
Runs `pipeline.py label va,vn` in labeler/ (same final-label rules as v0.1: final yes needs >=2 models incl. Neon; canary hit voids the consult; positives need t_sec) then writes
labels_v3/labels.jsonl, plan.json, patient_map.json, split.tsv. Rows are tagged label_run. Reports completeness.  usage: v3_labels_merge.py [sets=va,vn]"""
import os,sys,subprocess,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
L=W+"labeler/"; sets=(sys.argv[1] if len(sys.argv)>1 else "va,vn").split(",")
sets=[s for s in sets if os.path.exists(L+"items_%s.json"%s)]
r=subprocess.run(["python3","-B","pipeline.py","label",",".join(sets)],cwd=L,capture_output=True,text=True,timeout=900); print(r.stdout[-1200:],r.stderr[-500:]); assert r.returncode==0
new=[json.loads(l) for l in open(L+"labels.jsonl")]; newu={r["consult_uid"] for r in new}
U=json.load(open(W+"data/universe.json")); pm=json.load(open(L+"patient_map.json"))
for r in new:
    r["label_run"]="sttft-v3-labeler"
    if not r.get("patient_key") and r["consult_uid"] in U: r["patient_key"]=U[r["consult_uid"]]["patient_key"]
old=[json.loads(l) for l in open(LAB0+"labels.jsonl")]
keep=[r for r in old if r["consult_uid"] not in newu]
for r in keep: r["label_run"]="labelrun-v2"
os.makedirs(LAB,exist_ok=True)
with open(LAB+"labels.jsonl","w") as f:
    for r in keep+new: f.write(json.dumps(r,ensure_ascii=False)+"\n")
plan=json.load(open(L+"plan.json")); json.dump(plan,open(LAB+"plan.json","w"))
pm=json.load(open(LAB0+"patient_map.json"))
for u,c in U.items(): pm.setdefault(u,c["patient_key"])
json.dump(pm,open(LAB+"patient_map.json","w"))
with open(LAB+"split.tsv","w") as f:
    f.write("consult_uid\tsource\tpatient_key\tsplit\n")
    for u,c in U.items(): f.write("%s\told_eta\t%s\t%s\n"%(u,c["patient_key"],c["split"]))
bycon=collections.defaultdict(list)
for r in new: bycon[r["consult_uid"]].append(r)
rep={"new_consults":len(bycon),"complete":sum(1 for rs in bycon.values() if all(x.get("complete") for x in rs)),"canary_hit":sum(1 for rs in bycon.values() if any(x.get("canary_hit") for x in rs)),
     "new_rows":len(new),"train_use":dict(collections.Counter(r["train_use"] for r in new)),"old_rows_kept":len(keep),"positives_new":sum(1 for r in new if r["train_use"]=="positive")}
json.dump(rep,open(W+"data/labels_merge_report.json","w"),indent=1); print(json.dumps(rep))
