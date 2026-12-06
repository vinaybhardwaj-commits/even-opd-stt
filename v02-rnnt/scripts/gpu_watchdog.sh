#!/bin/bash
# STOPS (never deletes) the GPU VM when (a) the driver process is gone (re-read from state/driver.pid every loop; 90 s grace for a relaunch), or (b) nothing changed for IDLE s.
# "Changed" = newest mtime of: t4 train_drive.log, t4 logs/ + out/ (depth 3), and VM logs/ work/ data/ out/ files (depth 4). Writes its own pidfile state/watchdog.pid.
# Test hooks (never set in production): WD_W (dir), WD_SLEEP, WD_GRACE, WD_DRY=1 (log instead of gcloud stop), WD_REMOTE_DIR (local dir standing in for the VM).
W=${WD_W:-$HOME/oc/fable/sttft-v3-20261205}; cd $W; export PATH=$HOME/google-cloud-sdk/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa
IDLE=${1:-2700}; SL=${WD_SLEEP:-300}; GR=${WD_GRACE:-90}; PIDF=state/watchdog.pid; last=$(date +%s)
echo $$ > $PIDF; trap '[ "$(cat $PIDF 2>/dev/null)" = "$$" ] && rm -f $PIDF' EXIT
log(){ echo "$(date +%FT%T) watchdog: $*" >> train_drive.log; }
stopvm(){ . state/gpu.env; log "$1 -> stopping $GPU_NAME"
  if [ -n "$WD_DRY" ]; then touch state/WATCHDOG_WOULD_STOP; else gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1; fi; touch state/WATCHDOG_STOPPED; }
dalive(){ local p; p=$(cat state/driver.pid 2>/dev/null); [ -n "$p" ] && kill -0 $p 2>/dev/null; }
newest(){ find "$@" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1; }
log "started pid $$ idle limit ${IDLE}s"
while true; do
  sleep $SL; [ -f state/gpu_released.done ] && { log "released, exiting"; exit 0; }
  . state/gpu.env
  if ! dalive; then sleep $GR; dalive || { stopvm "driver pid $(cat state/driver.pid 2>/dev/null) gone"; exit 0; }; fi
  l1=$(stat -c %Y train_drive.log 2>/dev/null || echo 0); l2=$(newest logs out -maxdepth 3); l2=${l2:-0}
  if [ -n "$WD_REMOTE_DIR" ]; then rem=$(newest $WD_REMOTE_DIR -maxdepth 4)
  else rem=$(timeout 40 ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ConnectTimeout=15 $GPU_USER@$GPU_HOST 'cd ~/oc/fable/sttft-v3-20261205; find logs work data out -maxdepth 4 -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1' 2>/dev/null | tail -1 | cut -d. -f1); fi
  rem=${rem:-0}; m=$l1; [ $l2 -gt $m ] && m=$l2; [ $rem -gt $m ] && m=$rem; now=$(date +%s)
  [ $m -gt $last ] && last=$m
  if [ $((now-last)) -gt $IDLE ]; then stopvm "no progress anywhere for $((now-last)) s"; exit 0; fi
done
