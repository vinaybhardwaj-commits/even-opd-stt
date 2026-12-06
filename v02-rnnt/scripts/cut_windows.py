"""cut each window of data/windows.jsonl to a 32 kbps mono mp3 (data/win_audio/<wid>.mp3). usage: cut_windows.py k n"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import *
import subprocess,collections,numpy as np
k,n=(int(sys.argv[1]),int(sys.argv[2])); LOG=W+"logs/cut_windows_%d.log"%k
ws=[json.loads(l) for l in open(W+"data/windows.jsonl")]; idx={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
by=collections.defaultdict(list)
for w in ws: by[w["uid"]].append(w)
os.makedirs(W+"data/win_audio",exist_ok=True); tmp=W+"data/tmp_wa_%d"%k; os.makedirs(tmp,exist_ok=True); ok=bad=0
for uid in sorted(by)[k::n]:
    if all(os.path.exists(W+"data/win_audio/%s.mp3"%w["wid"]) for w in by[uid]): ok+=1; continue
    f=audio_file(idx[uid]["audio"],tmp)
    if not f: bad+=1; log("no audio "+uid,LOG); continue
    wav=read16k(f)
    for w in by[uid]:
        x=wav[int(w["t0"]*16000):int(w["t1"]*16000)]; pcm=(np.clip(x,-1,1)*32767).astype("<i2").tobytes()
        p=subprocess.run(["ffmpeg","-v","error","-y","-f","s16le","-ar","16000","-ac","1","-i","-","-b:a","32k",W+"data/win_audio/%s.mp3"%w["wid"]],input=pcm,capture_output=True)
        if p.returncode: log("ffmpeg fail "+w["wid"],LOG)
    ok+=1
    if f.startswith(tmp): os.remove(f)
log("CUTW_DONE ok %d bad %d"%(ok,bad),LOG)
