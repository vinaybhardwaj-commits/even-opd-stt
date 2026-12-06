"""hours of training/dev utterances by language and split (from data/utts.jsonl); out/data_hours.json"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import collections
h=collections.defaultdict(float); n=collections.Counter(); c=collections.defaultdict(set)
for l in open(W+"data/utts.jsonl"):
    u=json.loads(l); h[(u["split"],u["lang"])]+=u["dur"]/3600; n[(u["split"],u["lang"])]+=1; c[u["split"]].add(u["uid"])
out={"hours":{"%s_%s"%k:round(v,2) for k,v in sorted(h.items())},"utts":{"%s_%s"%k:v for k,v in sorted(n.items())},"consults":{k:len(v) for k,v in c.items()}}
out["total_hours"]=round(sum(h.values()),2); os.makedirs(W+"out",exist_ok=True); json.dump(out,open(W+"out/data_hours.json","w"),indent=1); print(json.dumps(out))
