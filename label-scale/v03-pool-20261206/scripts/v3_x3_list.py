"""words whose top-3 IndicXlit forms are needed for clinical slots in prepare_data (CLINSET + every consult's hint-term words, windows_hints.json); and all Latin words for the top-1 cache.
Writes data/x3_need.jsonl ({w,lang} not yet in xlit_top3.jsonl) and data/xw_hint_words.txt (hint-term words)."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
src=open(os.path.dirname(os.path.abspath(__file__))+"/prepare_data.py").read()
seg=src[src.index("COMMON=set("):src.index("CLINSET-=COMMON")+len("CLINSET-=COMMON")]
_LXG=json.load(open(W+"data/lexicon_v1.json"))["global"]; ns={"_LXG":_LXG,"re":re}; exec(seg,ns); COMMON=ns["COMMON"]; CLINSET=ns["CLINSET"]
HW=set()
for u,v in json.load(open(W+"data/windows_hints.json")).items():
    HW|={x.lower() for t in v["terms"] for x in re.findall(r"[A-Za-z]{5,}",t)}
HW-=COMMON
from seglib import load_segments
seen=set()                                   # Latin words that actually occur in the corpus text (Saaras segments of the index consults + Neon outputs): top-3 forms are only needed for these
for l in open(W+"data/index.jsonl"):
    i=json.loads(l)
    try:
        for sg in load_segments(i["saaras"],retag=True): seen|={w.lower() for w in re.findall(r"[A-Za-z]+",sg["text"])}
    except Exception: pass
if os.path.exists(W+"data/mw_words.txt"): seen|={x.strip() for x in open(W+"data/mw_words.txt") if x.strip()}
words=sorted((CLINSET|HW)&seen)
done=set()
if os.path.exists(W+"data/xlit_top3.jsonl"):
    for l in open(W+"data/xlit_top3.jsonl"): r=json.loads(l); done.add((r["w"],r["lang"]))
n=0
with open(W+"data/x3_need.jsonl","w") as f:
    for w in words:
        for l_ in ("kn","hi","te"):
            if (w,l_) not in done: f.write(json.dumps({"w":w,"lang":l_})+"\n"); n+=1
open(W+"data/xw_hint_words.txt","w").write("\n".join(sorted(HW)))
log("x3 need %d (clin words %d, hint words %d)"%(n,len(CLINSET),len(HW)),W+"logs/x3_list.log")
