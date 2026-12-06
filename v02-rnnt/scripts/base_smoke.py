"""Smoke test: base IndicConformer CTC decode of 5 non-held-out consults (first utterances), CER vs Saaras text. CPU only (GPU is shared with the cutter)."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import *; from base_model import Base; from cer import *
import random,tempfile,time
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]
held=heldout_uids(); hp=heldout_patients()
assert not any(i["consult_uid"] in held or i["patient_key"] in hp for i in idx)
random.seed(1); random.shuffle(idx)
B=Base("cpu"); tmp=tempfile.mkdtemp(dir=W+"data"); done=0; out=[]
for i in idx:
    if not i.get("audio"): continue
    f=audio_file(i["audio"],tmp)
    if not f: print("no audio",i["consult_uid"]); continue
    segs=group(load_segments(i["saaras"]))
    if not segs: continue
    wav=read16k(f); print(i["consult_uid"],"dur %.0fs"%(len(wav)/16000),"groups",len(segs),flush=True)
    for g in segs[2:5]:
        t=time.time(); x=wav[int(g["t0"]*16000):int(g["t1"]*16000)]
        lp,n=B.logprobs(x,g["lang"]); h=B.greedy(lp,g["lang"])
        r={"uid":i["consult_uid"],"lang":g["lang"],"dur":round(g["t1"]-g["t0"],1),"cer":round(cer(g["text"],h),3),"ref":g["text"][:90],"hyp":h[:90],"sec":round(time.time()-t,1)}
        print(json.dumps(r,ensure_ascii=False),flush=True); out.append(r)
    done+=1
    if done>=5: break
json.dump(out,open(W+"logs/base_smoke.json","w"),ensure_ascii=False,indent=1)
print("MEAN CER %.3f over %d utts"%(sum(o["cer"] for o in out)/max(1,len(out)),len(out)))
