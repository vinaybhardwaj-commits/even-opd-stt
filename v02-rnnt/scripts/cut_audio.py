"""t4, CPU, nice. Fetch consult audio (local flac or R2 read-only), cut each kept utterance (data/utts.jsonl) to 16 kHz mono FLAC under data/audio/<uid>/<id>.flac.
Resumable. usage: cut_audio.py [shard k of n]"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import *
import soundfile as sf,shutil,collections
k,n=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (0,1)
LOG=W+"logs/cut_audio_%d.log"%k
utts=[json.loads(l) for l in open(W+"data/utts.jsonl")]
idx={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
by=collections.defaultdict(list)
for u in utts: by[u["uid"]].append(u)
uids=sorted(by)[k::n]; tmp=W+"data/tmp_audio_%d"%k; os.makedirs(tmp,exist_ok=True)
ok=bad=0
for uid in uids:
    d=W+"data/audio/"+uid; 
    if all(os.path.exists("%s/%s.flac"%(d,u["id"])) for u in by[uid]): ok+=1; continue
    a=idx[uid].get("audio")
    f=audio_file(a,tmp) if a else None
    if not f: bad+=1; log("no audio "+uid,LOG); continue
    wav=read16k(f); os.makedirs(d,exist_ok=True)
    for u in by[uid]:
        x=wav[int(u["t0"]*16000):int(u["t1"]*16000)]
        if len(x)<8000: continue
        sf.write("%s/%s.flac"%(d,u["id"]),x,16000,format="FLAC")
    ok+=1
    if f.startswith(tmp): os.remove(f)
    if ok%25==0: log("consults done %d bad %d"%(ok,bad),LOG)
log("CUT_DONE ok %d bad %d"%(ok,bad),LOG)
