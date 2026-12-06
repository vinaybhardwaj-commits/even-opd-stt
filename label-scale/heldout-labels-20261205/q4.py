import sys,json,os; sys.dont_write_bytecode=True
sys.path.insert(0,"/home/eta/dev/eta-lab/studies/2026-09-24-surgery-30")
import mb
need=json.load(open("rx_dxtest.json"))
rx=list(need)[:3]
for t in ("individuals-prescriptions__assessments","individuals-prescriptions__assessments__diagnoses","individuals-prescriptions__presenting_complaints"):
    c,r,tr=mb.query("select column_name from information_schema.columns where table_name=$$%s$$ order by ordinal_position"%t); print(t,[x[0] for x in r][:25])
