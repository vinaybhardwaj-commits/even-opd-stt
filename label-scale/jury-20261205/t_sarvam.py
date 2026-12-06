import sys,os,json,csv,subprocess
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab-run/kit"))
from reb import sarvam_lane as sl
gw=sl.Gateway()
ho=list(csv.DictReader(open(os.path.expanduser("~/oc/fable/nextevent-v2-20261205/heldout600.tsv")),delimiter="\t"))
kn=[r for r in ho if r["lang"]=="kn-IN" and r["saaras_path"]][:2]
for r in kn:
    pth=r["audio_path"].split(" (")[0].replace("~",os.path.expanduser("~"))
    # r2
    prefix=pth.split("consult/clips/")[1].rsplit("/consult.flac",1)[0]
    dst=f"tmp/{r[chr(99)+chr(111)+chr(110)+chr(115)+chr(117)+chr(108)+chr(116)+chr(95)+chr(117)+chr(105)+chr(100)]}.flac"
    cmd=f"source ~/oc/fable/stt17-20261202/r2audio.sh; rclone copyto ea:eta-audio/consult-clips/{prefix}/consult.flac {dst} 2>&1|tail -2"
    subprocess.run(["bash","-c",cmd],timeout=250)
    print(dst, os.path.exists(dst) and os.path.getsize(dst))
    w=subprocess.run(["ffmpeg","-v","error","-ss","60","-t","15","-i",dst,"-ac","1","-ar","16000","-f","wav","-"],capture_output=True).stdout
    for mode in ("translate","transcribe"):
        try:
            j,n=gw.call_form("/speech-to-text",{"model":sl.STT_MODEL,"mode":mode},"file","chunk.wav",w,"audio/wav")
            print(mode, json.dumps(j,ensure_ascii=False)[:600])
        except Exception as e: print(mode,"ERR",str(e)[:300])
