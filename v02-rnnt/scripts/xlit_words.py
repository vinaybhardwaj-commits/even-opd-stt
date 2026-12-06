"""usage: xlit_words.py WORDS_FILE  -> transliterates every (word,lang) of the file (one word per line) for kn/hi/te into data/xlit_cache.jsonl via 3 parallel IndicXlit procs (top-1; topk variants file for clinical words: data/xlit_top3.jsonl)"""
import os,sys,json,subprocess
W=os.path.expanduser("~/oc/fable/sttft-v3-20261205/"); cache_p=W+"data/xlit_cache.jsonl"
words=sorted({l.strip().lower() for l in open(sys.argv[1]) if l.strip().isalpha()})
done=set()
for l in open(cache_p): r=json.loads(l); done.add((r["w"],r["lang"]))
procs=[]
for l in ("kn","hi","te"):
    todo=[w for w in words if (w,l) not in done]; print(l,"todo",len(todo),flush=True)
    tin=W+"data/xw_in_%s.jsonl"%l
    with open(tin,"w") as f:
        for w in todo: f.write(json.dumps({"w":w,"lang":l})+"\n")
    procs.append(subprocess.Popen([W+"venv_xlit/bin/python","-B",W+"scripts/xlit_batch.py",tin,W+"data/xw_out_%s.jsonl"%l],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")))
for p in procs: p.wait()
with open(cache_p,"a") as f:
    for l in ("kn","hi","te"):
        for ln in open(W+"data/xw_out_%s.jsonl"%l): f.write(ln)
print("XLIT_WORDS_DONE",flush=True)
