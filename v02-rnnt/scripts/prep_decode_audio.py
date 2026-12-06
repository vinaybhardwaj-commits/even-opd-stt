"""t4 CPU: for each held-out consult that has a Mini transcript (mini_tx), cut the IndicConformer-routed segments from its audio -> data/decode_audio/<uid>/<i>.flac,
manifest data/decode_segs.jsonl (all segments kept so the final transcript can be rebuilt). Re-runnable; picks up new mini_tx files."""
import os,sys,subprocess; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import *
import soundfile as sf
LOG=W+"logs/prep_decode_audio.log"
rows={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
tmp=W+"data/tmp_dec"; os.makedirs(tmp,exist_ok=True)
done=set()
mp=W+"data/decode_segs.jsonl"
if os.path.exists(mp):
    for l in open(mp): done.add(json.loads(l)["uid"])
n=0;skip=0;LIM=int(os.environ.get("LIMIT","0"))
with open(mp,"a") as M:
    for p in sorted(glob.glob(NV1+"mini_tx/*.json")):
        uid=os.path.basename(p)[:-5]
        if LIM and n>=LIM: break
        if uid in done or uid not in rows: continue
        t=json.load(open(p))
        if t.get("status")!="ok": skip+=1; continue
        segs=t["segments"]; ic=[i for i,s in enumerate(segs) if s.get("engine")=="indicconformer" and s.get("lang") in LANGS and s["end"]-s["start"]>=0.5]
        a=rows[uid]["audio_path"].replace("~",os.path.expanduser("~")); a=a.split(" (")[0]
        rel=a.split("/consult/clips/")[1].rsplit("/consult.flac",0)[0] if "/consult/clips/" in a else None
        f=None
        if os.path.exists(a): f=a
        elif rel:
            r2=rel.rsplit("/consult.flac",1)[0]; d=tmp+"/"+uid+".flac"
            subprocess.run(["bash","-c",'source %s; rclone copyto "ea:eta-audio/consult-clips/%s/consult.flac" "%s" 2>&1 | tail -1'%(R2SH,r2,d)],capture_output=True,timeout=280)
            f=d if os.path.exists(d) else None
        if not f: log("no audio %s"%uid,LOG); skip+=1; continue
        wav=read16k(f); od=W+"data/decode_audio/"+uid; os.makedirs(od,exist_ok=True)
        for i in ic:
            s=segs[i]; x=wav[int(s["start"]*16000):int(s["end"]*16000)]
            sf.write("%s/%d.flac"%(od,i),x,16000,format="FLAC")
        M.write(json.dumps({"uid":uid,"segments":segs,"ic_idx":ic,"audio_sec":t.get("audio_sec")})+"\n"); M.flush(); n+=1
        if f.startswith(tmp): os.remove(f)
log("decode audio prepared for %d new consults (skipped %d)"%(n,skip),LOG)
