#!/usr/bin/env python3
# Pipeline sentinel: one cycle per run. Env overrides (for tests): SENT_STATE, SENT_ALERTS, SENT_WATCH, SENT_NOGPU=1
import os,re,glob,json,time,subprocess,hashlib,datetime as dt
H=os.path.expanduser("~/oc/fable/"); OPS=H+"stt-ops-20261206/"
ST=os.environ.get("SENT_STATE",OPS+"state/"); ALERTS=os.environ.get("SENT_ALERTS",H+"ALERTS.log")
WATCH=os.environ.get("SENT_WATCH",OPS+"watch.tsv"); OUTBOX=ST+"ubus_pending.txt"
os.makedirs(ST,exist_ok=True)
BUILTIN=[
 ("v0.2",H+"sttft-v3-20261205","state/driver.pid","logs/driver.out,logs/*.log,train_drive.log","state/gpu.env"),
 ("v0.4",H+"unified-v04-20261206","state/driver.pid","logs/driver.log,logs/driver.out,logs/*.log","state/gpu.env"),
 ("whisperB",H+"whisperft-ctx-20261206","state_b/driver.pid","logs/driver_b.log,logs/driver_b.out","state_b/gpu.env"),
]
PAT=re.compile(r"JOB_FAIL|failed|Traceback|exit rc=[1-9]|MISMATCH|CAP")
S=json.load(open(ST+"s.json")) if os.path.exists(ST+"s.json") else {"seen":[],"off":{},"gpu0":{}}
now=time.time()
def alert(track,kind,line):
    k=hashlib.md5((track+kind+line).encode()).hexdigest()
    if k in S["seen"]: return
    S["seen"].append(k); t=dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    msg="%s %s %s %s"%(t,track,kind,line.strip()[:300])
    open(ALERTS,"a").write(msg+"\n"); open(OUTBOX,"a").write(msg+"\n")
def rd(p):
    try: return open(p).read().strip()
    except Exception: return ""
tracks=[] if os.environ.get("SENT_NOBUILTIN") else list(BUILTIN)
if os.path.exists(WATCH):
    for l in open(WATCH):
        if l.startswith("#") or not l.strip(): continue
        f=l.rstrip("\n").split("\t")+[""]*5
        d=os.path.expanduser(f[1]); tracks.append((f[0],d,f[2],f[3],f[4]))
for tr,d,pidf,globs,genv in tracks:
    d=d.rstrip("/")+"/"
    files=[]
    for g in globs.split(","):
        files+=glob.glob(d+g.strip())
    files=sorted(set(files)); done=False; newest=0; newlines=[]
    for f in files:
        try: sz=os.path.getsize(f); mt=os.path.getmtime(f)
        except OSError: continue
        newest=max(newest,mt)
        txt=open(f,errors="ignore").read() if sz<50e6 else ""
        if "ALL DONE" in txt[-20000:]: done=True
        if f not in S["off"]: S["off"][f]=sz; continue   # first sight: baseline at EOF
        if sz<S["off"][f]: S["off"][f]=0
        if sz>S["off"][f]:
            with open(f,"rb") as fh:
                fh.seek(S["off"][f]); chunk=fh.read().decode(errors="ignore")
            S["off"][f]=sz
            for ln in chunk.splitlines():
                newlines.append(ln)
                if PAT.search(ln): alert(tr,"LOGLINE",ln)
    # (a) dead driver
    pid=rd(d+pidf) if pidf else ""; alive=False
    if pid.isdigit(): alive=os.path.exists("/proc/"+pid)
    if not alive and not done:
        alert(tr,"DEAD_DRIVER","pid=%s (%s) dead/missing, no ALL DONE line"%(pid or "none",pidf))
    # (d) stale log
    if alive and newest and now-newest>45*60:
        alert(tr,"NO_LOG_45MIN","no log line since %s"%dt.datetime.fromtimestamp(newest).strftime("%H:%M"))
        # re-arm hourly: key includes the last-activity time, so fires once per stall
    # (c) idle GPU
    ge=d+genv if genv else ""
    if alive and ge and os.path.exists(ge) and not os.environ.get("SENT_NOGPU"):
        env=dict(l.strip().split("=",1) for l in open(ge) if "=" in l and not l.startswith("#"))
        tail=[]
        for f in files:
            try: tail+=open(f,errors="ignore").read().splitlines()[-15:] if os.path.getmtime(f)>now-1200 else []
            except Exception: pass
        busy=any(re.search(r"train|decode",l,re.I) for l in tail)
        name=env.get("GPU_NAME","?")
        if busy:
            try:
                r=subprocess.run("ssh -i %s -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o BatchMode=yes %s@%s 'nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits'"%(os.path.expanduser(env.get("GPU_KEY","")),env.get("GPU_USER","eta"),env.get("GPU_HOST")),shell=True,capture_output=True,text=True,timeout=40)
                u=[int(x) for x in r.stdout.split() if x.isdigit()]
                if not u: S["gpu0"][name]=0   # unreachable: no evidence of 0%; reset
                elif max(u)==0: S["gpu0"][name]=S["gpu0"].get(name,0)+1
                else: S["gpu0"][name]=0
            except Exception: S["gpu0"][name]=0
            if S["gpu0"].get(name,0)>=3:
                alert(tr,"GPU_IDLE","%s util 0%% on %d consecutive checks during train/decode (since %s)"%(name,S["gpu0"][name],dt.datetime.now().strftime("%H")))
        else: S["gpu0"][name]=0
S["seen"]=S["seen"][-2000:]
json.dump(S,open(ST+"s.json","w"))
