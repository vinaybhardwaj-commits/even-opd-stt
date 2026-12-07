import sys,json; sys.dont_write_bytecode=True; sys.path.insert(0,'.')
from dev import *
thr=float(sys.argv[1]); src=sys.argv[2]; dst=sys.argv[3]; import exp1
if src!='plain': exp1.TX=src
log=run(sorted(F516),thr,dst); json.dump(log,open(dst+'.rewrites.json','w'),ensure_ascii=False)
print(len(log),collections.Counter(k for _,_,_,k,_ in log))
