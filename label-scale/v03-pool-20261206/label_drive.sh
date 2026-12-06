#!/bin/bash
# v0.3 pool label driver (resumable). prep (VAD + mp3 + GCS upload) in 4 shards -> items_vp.json -> cost gate (INR 25000) -> runset vp (Hydrogen + Neon, Carbon tiebreak) -> pipeline label -> labels_v3.
W=$HOME/oc/fable/v03-pool-20261206; L=$W/labeler; cd $L
. $HOME/oc/fable/gcp_env.sh; export PYTHONDONTWRITEBYTECODE=1
log(){ echo "$(date +%FT%T) $*" | tee -a $W/logs/label_drive.log; }
log "label driver start pid $$"
if [ ! -f $W/state/labprep.done ]; then
  PIDS=""
  for k in 0 1 2 3 4 5 6 7; do ( nice -n 8 python3 -B prep_new.py $k 8 >> $W/logs/labprep_$k.log 2>&1 ) & PIDS="$PIDS $!"; done
  wait $PIDS
fi
python3 - <<'PY' || { log "ITEMS BUILD FAILED"; exit 1; }
import json,glob,os
L=os.path.expanduser("~/oc/fable/v03-pool-20261206/labeler/"); plan=json.load(open(L+"plan_new.json"))
seen={}
for f in sorted(glob.glob(L+"items_new_w*.jsonl")):
    for l in open(f):
        o=json.loads(l); seen[o["id"]]=o
items=list(seen.values()); json.dump({"set":"vp","items":items},open(L+"items_vp.json","w"))
nw=sum(len(i["windows"]) for i in items); est=nw*4.85*1.3   # v0.2 measured INR 4.85 per window (h+n+c), 1.3x margin
print("items_vp",len(items),"of plan",len(plan),"with windows",sum(1 for i in items if i["windows"]),"windows",nw,"est INR %.0f"%est)
json.dump({"items":len(items),"plan":len(plan),"windows":nw,"est_inr":round(est),"basis":"v0.2 measured INR 4.85/window x1.3"},open(os.path.expanduser("~/oc/fable/v03-pool-20261206/data/label_cost_estimate.json"),"w"))
import sys
if est>25000: sys.exit(75)
PY
rc=$?; [ $rc -eq 75 ] && { log "GATE: estimate over INR 25000, STOP and report"; touch $W/state/GATE_STOP; exit 75; }
touch $W/state/labprep.done; log "labprep done"
nice -n 5 python3 -B runset.py vp >> $W/logs/runset_vp.log 2>&1
grep -q "SET DONE vp" $W/logs/runset_vp.log && log "runset vp finished" || { log "WARNING runset vp ended without SET DONE"; exit 2; }
python3 -B pipeline.py label vp >> $W/logs/label_merge.log 2>&1 && log "labels merged (labeler/labels.jsonl)" || { log "label merge failed"; exit 3; }
python3 -c "
import json
t=sum(json.loads(l).get('inr',0) for l in open('spend.jsonl'))
print('labeler spend INR %.1f'%t)" | tee -a $W/logs/label_drive.log
touch $W/state/label.done; log "LABEL DONE"
