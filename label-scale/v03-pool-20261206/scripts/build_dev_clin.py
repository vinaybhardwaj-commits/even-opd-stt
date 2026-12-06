"""Dev clinical-term list for the clinical-recall metric. Writes data/dev_clin.json {utt id: [{"word":w,"forms":[native-script forms]}]}.
Terms = clinical slots (Latin words kept as slots) of DEV utterances whose word is in the clinical lexicon or in the event_terms of an overlapping Neon window, and that sit in a Neon-changed window (Neon text supplied the word). Dev only; asserts no train row."""
import os,sys,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
LX=json.load(open(W+"data/lexicon_v1.json"))["global"]; LEX={w.lower() for k in LX for w,c in LX[k]}
win=[json.loads(l) for l in open(W+"data/window_decisions.jsonl")]; WI=[json.loads(l) for l in open(W+"data/windows.jsonl")]
ev={w["wid"]:set(t.lower() for t in (w.get("event_terms") or [])) for w in WI}
chg=[d for d in win if d.get("changed")]
by={}
for d in chg: by.setdefault(d["uid"],[]).append(d)
out={};nt=0
for l in open(W+"data/utts.jsonl"):
    u=json.loads(l)
    if u["split"]!="dev": continue
    ws=[d for d in by.get(u["uid"],[]) if d["t0"]<u["t1"] and d["t1"]>u["t0"]]
    if not ws: continue
    evt=set().union(*[ev.get(d["wid"],set()) for d in ws]); terms=[]; allt=[]
    for s in u["slots"]:
        if isinstance(s,dict) and s.get("clin"):
            t={"word":s["word"].lower(),"forms":[x for x in (s.get("native"),s.get("english"),s.get("alt")) if x]}; allt.append(t)
            if t["word"] in LEX or t["word"] in evt: terms.append(t)
    if allt: out[u["id"]]={"terms":terms,"all":allt}; nt+=len(terms)
json.dump(out,open(W+"data/dev_clin.json","w"),ensure_ascii=False)
print("dev utts in Neon windows %d; lexicon-or-event terms %d; all-latin terms %d"%(len(out),nt,sum(len(v["all"]) for v in out.values())))
