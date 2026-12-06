import sys,json,os,collections; sys.dont_write_bytecode=True
sys.path.insert(0,"/home/eta/dev/eta-lab/studies/2026-09-24-surgery-30")
import mb
out=json.load(open("rx_dxtest.json")); rx=sorted(out)
def q(sql):
    c,r,t=mb.query(sql); assert not t; return [dict(zip(c,x)) for x in r]
n=0
for i in range(0,len(rx),300):
    IN=",".join("$$%s$$"%x for x in rx[i:i+300])
    for r in q("select a._parent_id p, d.diagnosis_or_impression n, d.is_differential_diagnosis df from \"individuals-prescriptions__assessments\" a join \"individuals-prescriptions__assessments__diagnoses\" d on d._parent_id=a._id where a._parent_id in (%s)"%IN):
        out[r["p"]]["dx"].append((r["n"],r["df"])); n+=1
print("dx rows",n,"rx with dx",sum(1 for v in out.values() if v["dx"]))
json.dump(out,open("rx_dxtest.json","w"))
import itertools; print([v["dx"] for v in itertools.islice((v for v in out.values() if v["dx"]),5)])
