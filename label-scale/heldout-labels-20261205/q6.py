import sys,json,os,collections; sys.dont_write_bytecode=True
sys.path.insert(0,"/home/eta/dev/eta-lab/studies/2026-09-24-surgery-30")
import mb
out=json.load(open("rx_dxtest.json")); rx=sorted(out)[:150]
IN=",".join("$$%s$$"%x for x in rx)
c,r,t=mb.query("select uid, general_practitioner_prescription__presenting_complaints::text pc, general_practitioner_prescription__plan_of_management::text pom, comorbidities::text cm from \"individuals-prescriptions\" where uid in (%s)"%IN)
nd=0;ns=0;nc=0
for u,pc,pom,cm in r:
    try: j=json.loads(pc or "[]")
    except Exception: j=[]
    if any(x.get("diagnoses") for x in j if isinstance(x,dict)): nd+=1
    if "surgery_or_procedure" in (pom or ""): ns+=1
    if cm and cm not in ("[]","null"): nc+=1
print(len(r),"with dx",nd,"with surgery/proc in pom",ns,"comorb",nc)
for u,pc,pom,cm in r[:40]:
    if pc and "diagnos" in pc: print(pc[:700]); break
for u,pc,pom,cm in r[:150]:
    if pom and "surgery_or_procedure" in pom: print(pom[:600]); break
