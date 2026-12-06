import sys,os,json
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-v2-20261205'))
import lib
from lib import norm
allc=lib.build_all(); out={}
for cu,c in allc.items():
    for t in c['terms']: out.setdefault(norm(t['term']),set()).add(cu)
json.dump({k:sorted(v) for k,v in out.items()},open(os.path.expanduser('~/oc/fable/labelrun-v2-20261205/decoy_sources.json'),'w'))
print('terms',len(out),'consults',len(allc))
