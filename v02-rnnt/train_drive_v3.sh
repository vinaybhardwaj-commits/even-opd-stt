#!/bin/bash
# Even OPD STT v0.2 driver (t4). Resumable (state/<stage>.done), stage scripts live in stages/ and are re-read on every iteration (stages/ORDER may grow while the driver runs).
# Launch (single instance, flock + pidfile, no pgrep on command lines):  setsid nohup bash train_drive_v3.sh >> train_drive.log 2>&1 < /dev/null &      Stop cleanly: touch state/STOP
. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
exec 9>$W/state/driver.lock; flock -n 9 || { echo "$(date +%FT%T) another driver holds the lock, exiting"; exit 0; }
echo $$ > $W/state/driver.pid
stop_vm(){ . $W/state/gpu.env; log "stopping $GPU_NAME (trap/exit)"; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1; }
trap 'rc=$?; if [ -f state/gpu.env ] && ! done_ gpu_released; then log "driver exit rc=$rc before GPU release"; stop_vm; fi; rm -f state/driver.pid' EXIT
log "driver v3 start pid $$"
while true; do
  stopq
  python3 - <<PY || { log "HARD STOP: D4 spend (label/neon/xlit) passed INR 60000 in spend.jsonl"; touch state/SPEND_STOP; exit 0; }
import json,sys
t=0
for l in open("$W/spend.jsonl"):
    o=json.loads(l)
    if o.get("what","").startswith(("label_gemini","neon_","xlit_")): t+=o.get("inr",0)
sys.exit(1 if t>60000 else 0)
PY
  NEXT=""; for s in $(grep -v '^#' stages/ORDER); do done_ $s || { NEXT=$s; break; }; done
  [ -z "$NEXT" ] && break
  log "STAGE START $NEXT"; t0=$(date +%s)
  bash stages/$NEXT.sh >> logs/stage_$NEXT.log 2>&1; rc=$?
  if [ $rc -eq 0 ]; then mark $NEXT; log "STAGE OK $NEXT ($(( $(date +%s)-t0 )) s)"
  elif [ $rc -eq 75 ]; then log "STAGE GATE-STOP $NEXT: see logs/stage_$NEXT.log (driver halts by design)"; touch state/GATE_STOP; exit 0
  else log "STAGE FAILED $NEXT rc=$rc: see logs/stage_$NEXT.log"; touch state/FAILED_$NEXT; exit 1; fi
done
log "ALL DONE. outputs in $W/out (pkg/*.nemo, onnx_dropin, results_v02.md, term_metrics_v02.md)"
