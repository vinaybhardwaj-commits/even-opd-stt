#!/usr/bin/env python3
# Half-hourly status for V: machine, stage, progress, ETA per step and overall. Read-only.
import os,re,glob,json,subprocess,datetime as dt
H=os.path.expanduser("~/oc/fable/"); now=dt.datetime.now()
def tail(p,n=400):
    try: return open(p,errors="ignore").read().splitlines()[-n:]
    except Exception: return []
def ts(l):
    m=re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)",l); return dt.datetime.fromisoformat(m.group(1)) if m else None
def alive(pat):
    return subprocess.run(["pgrep","-f",pat],capture_output=True).returncode==0
def vm(name,zone):
    try:
        r=subprocess.run(["bash","-c",". ~/oc/fable/gcp_env.sh; gcloud compute instances describe %s --zone %s --project clinical-infra --format='value(status)'"%(name,zone)],capture_output=True,text=True,timeout=40)
        return r.stdout.strip() or "?"
    except Exception: return "?"
def hm(m): m=int(max(0,m)); return "%dh%02d"%(m//60,m%60)
def fin(m): return (now+dt.timedelta(minutes=m)).strftime("%H:%M")
def plan(stages,cur,elapsed,est,frac=None):
    i=stages.index(cur) if cur in stages else 0
    if frac: left=elapsed/frac*(1-frac) if frac>0.02 else est[cur]
    else: left=max(est[cur]-elapsed,10)
    rest=sum(est[s] for s in stages[i+1:]); return left,left+rest
out=[]
# --- v0.2
L=tail(H+"sttft-v3-20261205/train_drive.log")
st=["s11_prepare","s12_cut","s13_gpu_up","s14_ship_env","s15_align","s16_ctc","s17_rnnt","s18_decode","s19_package","s20_gpu_release","s21_upload","s22_eval"]
est=dict(s11_prepare=60,s12_cut=150,s13_gpu_up=15,s14_ship_env=30,s15_align=480,s16_ctc=240,s17_rnnt=120,s18_decode=60,s19_package=30,s20_gpu_release=5,s21_upload=20,s22_eval=180)
starts=[(ts(l),l.split()[-1]) for l in L if "STAGE START" in l]; cur,t0=(starts[-1][1],starts[-1][0]) if starts else ("?",now)
done=any("ALL DONE" in l for l in L[-5:]); el=(now-t0).total_seconds()/60
up=alive("train_drive_v3"); E=dict(l.split("=",1) for l in open(H+"sttft-v3-20261205/state/gpu.env").read().split() if "=" in l); g=E.get("GPU_NAME","?")+" "+vm(E.get("GPU_NAME",""),E.get("GPU_ZONE",""))
fr=None
if cur=="s15_align":
    try:
        ll=[x for x in open(H+"sttft-v3-20261205/logs/align.log").read().splitlines() if x.startswith("processed")]
        q=ll[-1].split(); fr=int(q[1])/int(q[2])
        p0=ll[max(0,len(ll)-60)].split()
        rate=(int(q[1])-int(p0[1]))/max(1,int(q[3].rstrip('s'))-int(p0[3].rstrip('s')))
        if rate>0: est["s15_align"]=el+(int(q[2])-int(q[1]))/rate/60; fr=None
    except Exception: fr=None
if cur in st and not done:
    a,b=plan(st,cur,el,est,fr); out.append("v0.2 Indic | t4%s, %s | %s running %s, step ETA %s | all done ~%s (%s) | driver %s"%("" ,g,cur,hm(el),fin(a),fin(b),hm(b),"up" if up else "DOWN"))
else: out.append("v0.2 Indic | %s | last: %s | driver %s"%(cur,L[-1][:90] if L else "-","up" if up else "DOWN"))
# --- whisper
L=tail(H+"whisperft-20261206/logs/driver.log")
st=["decode_base","make_final","smoke_gpu","train","heldout","convert","finish"]
est=dict(decode_base=45,make_final=10,smoke_gpu=10,train=210,heldout=40,convert=15,finish=30)
dn=[l.split()[-1] for l in L if "STEP DONE" in l]; cur=next((s for s in st if s not in dn),"finish")
polls=[l for l in L if l.split()[1:2]==["poll"] and cur in l] if L else []
frac=None; el=0
if polls:
    m=re.search(r"(\d+)/(\d+) (\d+)s",polls[-1]); 
    if m: frac=int(m.group(1))/max(1,int(m.group(2))); el=int(m.group(3))/60
    else:
        m=re.search(r" (\d+)s",polls[-1]); el=int(m.group(1))/60 if m else 0
gi=re.findall(r"gpu INR (\d+)","\n".join(L)); g=vm("eta-ft-gpu4","asia-northeast1-a"); up=os.path.exists("/proc/"+open(H+"whisperft-20261206/state/driver.pid").read().strip())
m2=re.search(r"step (\d+)/(\d+).*?eta (\d+) min",polls[-1]) if polls else None
if m2:
    frac=int(m2.group(1))/int(m2.group(2)); left=int(m2.group(3)); i=st.index(cur); a=left; b=left+sum(est[s] for s in st[i+1:]); el=0
else:
    a,b=plan(st,cur,el,est,frac)
out.append("Whisper EN v0.1 | DONE (trained, uploaded) | gpu4 stopped") if os.path.exists(os.path.expanduser("~/oc/fable/whisperft-20261206/state/upload.done")) else out.append("Whisper EN | t4 + gpu4 %s | %s %s%s, step ETA %s | all done ~%s (%s) | GPU INR %s | driver %s"%(g,cur,hm(el)," %.0f%%"%(frac*100) if frac else "",fin(a),fin(b),hm(b),gi[-1] if gi else "0","up" if up else "DOWN"))
# --- v0.3 data
L=tail(H+"v03-pool-20261206/logs/data_drive.log")
try: allst=re.findall(r"\b(d\d+)\b",open(H+"v03-pool-20261206/data_drive.sh").read()); allst=sorted(set(allst),key=lambda s:int(s[1:]))
except Exception: allst=[]
starts=[(ts(l),l.split()[-1]) for l in L if "STAGE START" in l]; cur,t0=(starts[-1][1],starts[-1][0]) if starts else ("?",now)
oks=[l.split()[-1] for l in L if "STAGE OK" in l]; done=any("DATA DONE" in l or "ALL DONE" in l for l in L[-5:])
el=(now-t0).total_seconds()/60; est={s:30 for s in allst}
up=alive("data_drive.sh")
if allst and cur in allst and not done:
    a,b=plan(allst,cur,el,est); out.append("v0.3 data | t4 | %s of %s running %s, step ETA %s | ready ~%s (%s) | driver %s"%(cur,allst[-1],hm(el),fin(a),fin(b),hm(b),"up" if up else "DOWN"))
else: out.append("v0.3 data | t4 | %s | last: %s"%("DONE" if done else cur,L[-1][:90] if L else "-"))


# --- v0.4 unified
try:
    L4=tail(H+"unified-v04-20261206/logs/driver.log")
    done4=[l.split()[-1] for l in L4 if "STEP DONE" in l]
    last=L4[-1] if L4 else "-"
    lt=ts(last) or now
    try: pid=open(H+"unified-v04-20261206/state/driver.pid").read().strip(); up4=os.path.exists("/proc/"+pid)
    except Exception: up4=False
    out.append("v0.4 unified | t4 + eta-ft-gpu6 %s | steps done: %s | last log %s ago: %s | driver %s" % (vm("eta-ft-gpu6","asia-northeast3-b"), ",".join(done4[-3:]) or "-", hm((now-lt).total_seconds()/60), last[20:110], "up" if up4 else "DOWN"))
except Exception as ex:
    out.append("v0.4 unified | status error %s" % str(ex)[:60])
# --- MedGemma 2 26B: live probe; READY only if it answers a real request
try:
    remote = ("n=$(systemctl show vllm -p NRestarts --value); s=$(date +%s%N); "
              "r=$(curl -s -m 25 localhost:8000/v1/chat/completions -H Content-Type:application/json "
              "-d '{\"model\":\"medgemma2\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}]}'); "
              "e=$(( ($(date +%s%N)-s)/1000000 )); echo \"$n|$e|$r\"")
    o = subprocess.run(["timeout","45","ssh","-n","-o","BatchMode=yes","-o","StrictHostKeyChecking=no","-i",os.path.expanduser("~/.ssh/eta_ft_gpu"),"eta@${GCP_VM_IP}",remote],capture_output=True,text=True,timeout=60).stdout.strip()
    n,e,r = (o.split("|",2)+["","",""])[:3]
    ok = '"choices"' in r
    out.append("MedGemma2 26B | eta-medgemma-1 4xL4 %s | %s | restarts %s" % (vm("eta-medgemma-1","asia-southeast1-a"), ("SERVING, test answer in %s ms" % e) if ok else "NOT SERVING (no answer to a test request)", n or "?"))
except Exception as ex:
    out.append("MedGemma2 26B | probe failed: %s" % str(ex)[:80])
def _alerts():
    r=[]
    for l in tail(H+"ALERTS.log",500):
        t=ts(l)
        if t and (now-t).total_seconds()<=3600: r.append(l)
    return r or ["ALERTS (last 60 min): none"]
print("\n".join(_alerts())); print(now.strftime("%H:%M IST")); print("\n".join(out))
