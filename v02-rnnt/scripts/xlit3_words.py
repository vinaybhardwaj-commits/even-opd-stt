"""usage: xlit3_words.py WORDLANG_FILE (jsonl {w,lang}) -> data/xlit_top3.jsonl via 3 parallel procs"""
import os,sys,json,subprocess
W=os.path.expanduser("~/oc/fable/sttft-v3-20261205/"); out=W+"data/xlit_top3.jsonl"
rows=[json.loads(l) for l in open(sys.argv[1])]; done=set()
if os.path.exists(out):
    for l in open(out): r=json.loads(l); done.add((r["w"],r["lang"]))
procs=[]
for l in ("kn","hi","te"):
    todo=[r for r in rows if r["lang"]==l and (r["w"],l) not in done]; print(l,len(todo),flush=True)
    tin=W+"data/x3_in_%s.jsonl"%l; open(tin,"w").write("".join(json.dumps(r)+"\n" for r in todo))
    if os.path.exists(W+"data/x3_out_%s.jsonl"%l): os.remove(W+"data/x3_out_%s.jsonl"%l)
    procs.append(subprocess.Popen([W+"venv_xlit/bin/python","-B",W+"scripts/xlit3_batch.py",tin,W+"data/x3_out_%s.jsonl"%l],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")))
for p in procs: p.wait()
with open(out,"a") as f:
    for l in ("kn","hi","te"):
        p_=W+"data/x3_out_%s.jsonl"%l
        if os.path.exists(p_): f.write(open(p_).read())
print("XLIT3_WORDS_DONE")
