import sys,json,csv,os,collections; sys.dont_write_bytecode=True
sys.path.insert(0,"/home/eta/dev/eta-lab/studies/2026-09-24-surgery-30")
import mb
F=os.path.expanduser("~/oc/fable/")
held={r["consult_uid"]:r for r in csv.DictReader(open(F+"nextevent-v2-20261205/heldout600.tsv"),delimiter="\t")}
need=json.load(open("need.json"))
LO=json.load(open(F+"labelrun-v2-20261205/linked_old.json"))["items"]
print("rx match LO",sum(1 for u in need if LO[u]["rx_uid"]==held[u]["rx_uid"]),len(need))
rx=sorted({held[u]["rx_uid"] for u in need})
def q(sql):
    c,r,t=mb.query(sql); assert not t; return [dict(zip(c,x)) for x in r]
out=collections.defaultdict(lambda:{"dx":[],"test":[],"comorb":[]})
for i in range(0,len(rx),300):
    IN=",".join("$$%s$$"%x for x in rx[i:i+300])
    for r in q("select _parent_id p, diagnosis__diagnosis_or_impression n, diagnosis__is_differential_diagnosis d from \"individuals-prescriptions__assessments\" where _parent_id in (%s)"%IN): out[r["p"]]["dx"].append((r["n"],r["d"]))
    for r in q("select _parent_id p, investigation__name n from \"individuals-prescriptions__further_investigation\" where _parent_id in (%s)"%IN): out[r["p"]]["test"].append(r["n"])
    for r in q("select _parent_id p, comorbidity__name n from \"individuals-prescriptions__comorbidities\" where _parent_id in (%s)"%IN): out[r["p"]]["comorb"].append(r["n"])
json.dump(out,open("rx_dxtest.json","w"))
print("rx",len(rx),"with dx",sum(1 for v in out.values() if v["dx"]),"test",sum(1 for v in out.values() if v["test"]),"comorb",sum(1 for v in out.values() if v["comorb"]))
import itertools
print(list(itertools.islice(((k[:4],v) for k,v in out.items()),3)))
