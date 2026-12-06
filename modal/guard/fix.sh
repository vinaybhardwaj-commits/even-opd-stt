cd ~/oc/fable/modal-20261206/guard
python3 - <<'PY'
s=open("watch.py").read().splitlines()
s[23]="    log(f\"STOP {a['app_id']} {a.get('description')} state={a.get('state')} reason={why} rc={r.returncode}\")"
open("watch.py","w").write("\n".join(s)+"\n")
PY
python3 -m py_compile watch.py && echo COMPILED
ps -p $(cat watch.pid) >/dev/null 2>&1 && { kill $(cat watch.pid); echo killed_old; } || echo old_dead
python3 - <<'PY'
import json,subprocess
exec(open("watch.py").read().split("while True")[0])
print([(a["app_id"],a["description"],a["state"]) for a in json.loads(subprocess.run([M,"app","list","--json"],env=ENV,capture_output=True,text=True).stdout)])
PY
setsid nohup python3 watch.py >/dev/null 2>&1 < /dev/null & echo $! > watch.pid; sleep 15; tail -2 watch.log; ps -p $(cat watch.pid) >/dev/null && echo WATCH_RUNNING
