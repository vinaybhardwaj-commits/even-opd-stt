"""F9 control pool: signed drugs/tests of OTHER patients (any role=signed, type drug/test), transliterated per language with IndicXlit (same xlit cache as the labels).
Output data/control_pool.json: {lang:[{"term","native","n","pk":[patient_keys that signed it]}]}"""
import os,sys,json,re,random,subprocess,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import LAB
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/"); NMAX=int(os.environ.get("CTRL_PER_LANG","700"))
def cs(r):
    s=r.get("target_text") or r.get("term") or ""; s=re.sub(r"\(.*?\)"," ",s); s=re.sub(r"[^A-Za-z ]"," ",s); return re.sub(r"\s+"," ",s).strip().lower()
by=collections.defaultdict(set)
for l in open(LAB+"labels.jsonl"):
    r=json.loads(l)
    if r["role"]=="signed" and r["type"] in ("drug","test"):
        s=cs(r)
        if s and len(s.split())<=3 and len(s)>=4: by[s].add(r["patient_key"])
terms=sorted(by,key=lambda t:(len(t.split())>1,t)); print("distinct signed terms",len(terms))
rng=random.Random(11); one=[t for t in terms if len(t.split())==1]; rng.shuffle(one); sel=one[:NMAX]
cache_p=W+"data/xlit_cache.jsonl"; cache={}
for l in open(cache_p): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
need=sorted({(w,l) for s in sel for w in s.split() for l in ("kn","hi","te")}-set(cache))
print("xlit needed",len(need))
if need:
    procs=[]
    for l in ("kn","hi","te"):
        tin=W+"data/xlit_in_ctrl_%s.jsonl"%l; outp=W+"data/xlit_ctrl_%s.jsonl"%l
        with open(tin,"w") as f:
            for w,ll in need:
                if ll==l: f.write(json.dumps({"w":w,"lang":ll})+"\n")
        procs.append(subprocess.Popen([W+"venv_xlit/bin/python","-B",W+"scripts/xlit_batch.py",tin,outp],env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")))
    for p_ in procs: p_.wait()
    with open(cache_p,"a") as f:
        for l in ("kn","hi","te"):
            for ln in open(W+"data/xlit_ctrl_%s.jsonl"%l): f.write(ln)
    for l in open(cache_p): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
out={l:[] for l in ("kn","hi","te")}
for s in sel:
    for l in out:
        ws=[cache.get((w,l)) for w in s.split()]
        if all(ws): out[l].append({"term":s,"native":" ".join(ws),"len":len("".join(ws)),"pk":sorted(by[s])})
json.dump(out,open(W+"data/control_pool.json","w"),ensure_ascii=False); print({l:len(v) for l,v in out.items()})
