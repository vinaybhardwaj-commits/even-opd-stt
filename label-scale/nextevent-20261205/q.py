import sys,os
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
c,r,tr=mb.query(sys.argv[1])
print(c)
for x in r[:int(sys.argv[2]) if len(sys.argv)>2 else 200]: print(x)
print(len(r),"rows",tr)
