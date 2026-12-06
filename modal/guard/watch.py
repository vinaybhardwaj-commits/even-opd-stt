#!/usr/bin/env python3
# Modal spend watchdog for workspace ${MODAL_WORKSPACE}. Acts ONLY on apps named eta-stt-*. Every 180 s:
#  - stops any eta-stt-* app that is deployed (deploys banned)
#  - stops any running eta-stt-* app when the ledger has no OPEN reservation
#  - stops all running eta-stt-* apps when worst-case committed spend passes the caps
import json, os, subprocess, time, datetime
G=os.path.expanduser("~/oc/fable/modal-20261206/guard"); L=G+"/ledger.tsv"; LOG=G+"/watch.log"
M=os.path.expanduser("~/oc/fable/modal-20261206/venv/bin/modal"); ENV=dict(os.environ, MODAL_PROFILE="ale")
DAY_CAP, PROJ_CAP = 150.0, 250.0
def log(s): open(LOG,"a").write(f"{datetime.datetime.now():%F %T} {s}\n")
def ledger():
    day=proj=0.0; opn=0; today=f"{datetime.date.today()}"
    for r in open(L) if os.path.exists(L) else []:
        c=r.rstrip("\n").split("\t")
        if len(c)<7: continue
        v=float(c[6]) if c[5]=="DONE" else float(c[4]); opn+=c[5]=="OPEN"
        proj+=v; day+=v if c[0].startswith(today) else 0
    return day,proj,opn
def apps():
    out=subprocess.run([M,"app","list","--json"],env=ENV,capture_output=True,text=True,timeout=90).stdout
    return [a for a in json.loads(out) if str(a.get("description","")).startswith("eta-stt-")]
def stop(a,why):
    r=subprocess.run([M,"app","stop",a["app_id"]],env=ENV,capture_output=True,text=True,timeout=90)
    log(f"STOP {a['app_id']} {a.get('description')} state={a.get('state')} reason={why} rc={r.returncode}")
while True:
    try:
        day,proj,opn=ledger(); over = day>DAY_CAP or proj>PROJ_CAP
        for a in apps():
            st=str(a.get("state","")).lower(); live = st not in ("stopped","stopping")
            if not live: continue
            if st=="deployed": stop(a,"deploy banned")
            elif opn==0: stop(a,"no OPEN ledger reservation")
            elif over: stop(a,f"cap exceeded day={day} proj={proj}")
        log(f"ok day={day:.2f} proj={proj:.2f} open={opn}")
    except Exception as e: log(f"ERR {e!r}")
    time.sleep(180)
