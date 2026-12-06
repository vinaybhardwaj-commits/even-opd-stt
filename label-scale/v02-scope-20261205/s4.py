import os,sys,json,glob,collections
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
from seglib import load_segments,group
OUT=os.path.expanduser("~/oc/fable/v02-scope-20261205/")
st=json.load(open(OUT+"stage1.json")); sidx=json.load(open(OUT+"sidx.json")); s3=json.load(open(OUT+"s3idx.json"))
index={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
FILL=os.path.expanduser("~/oc/fable/saarasfill-20261205/")
fm={r["consult_uid"]:r for r in tsv(FILL+"manifest.tsv")}
RET={"hi":8.66/11.92,"kn":7.65/11.17,"te":1.72/2.42}
def gh(path):
    c=collections.Counter()
    for g in group(load_segments(path,retag=True)): c[g["lang"]]+=(g["t1"]-g["t0"])/3600
    return c
def path_of(u):
    if u in sidx: return sidx[u]["path"]
    r=fm.get(u)
    if r and r["status"]=="ok":
        p=FILL+"tx/%s.json"%u
        if os.path.exists(p): return p
    return None
rows=[]
for cat in ("incomplete_with_saaras","canary","split_test","no_saaras","incomplete_no_saaras"):
    tot=collections.Counter(); n=0; nn=0; v3=0; sp=collections.Counter()
    for u in st[cat]:
        if u in index: continue
        nn+=1; p=path_of(u)
        if not p:
            if u in s3: v3+=1
            continue
        n+=1; tot.update(gh(p))
    est={l:round(tot[l]*RET[l],1) for l in RET}
    print(cat,"not-in-index",nn,"with v4/fill text",n,"v3-only",v3,"group_h",{l:round(tot[l],1) for l in RET},"total %.1f"%sum(tot.values()),"est kept h",est,"total %.1f"%sum(est.values()))
# split of dropped incomplete
print("incomplete not-in-index: split",collections.Counter(json.loads(json.dumps({}))) )
# alignment sensitivity
sc=[json.loads(l) for l in open(W+"data/align_scores.jsonl")]
keptids={json.loads(l)["id"] for f in ("train","dev") for l in open(W+"data/%s.jsonl"%f)}
import itertools
def hh(f): 
    c=collections.Counter()
    for s in sc:
        if s["id"] not in keptids and f(s): c[s["lang"]]+=s["dur"]/3600
    return {k:round(v,2) for k,v in c.items()},round(sum(c.values()),2)
print("dropped nll 5-6 (cer<=.85)",hh(lambda s:5<s["nll_per_tok"]<=6 and s["base_cer"]<=.85))
print("dropped nll 6-8",hh(lambda s:6<s["nll_per_tok"]<=8))
print("dropped nll >8",hh(lambda s:s["nll_per_tok"]>8))
print("dropped cer .85-1.0 (nll<=5)",hh(lambda s:.85<s["base_cer"]<=1.0 and s["nll_per_tok"]<=5))
print("dropped cer >1.0 (nll<=5)",hh(lambda s:s["base_cer"]>1.0 and s["nll_per_tok"]<=5))
print("dropped token_rate only",hh(lambda s:s["nll_per_tok"]<=5 and s["base_cer"]<=.85))
