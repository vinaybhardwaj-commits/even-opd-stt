#!/bin/bash
# STOPS (never deletes) the GPU VM when the driver process is gone, or nothing changed on t4 or the VM for IDLE seconds. Pidfile state_b/watchdog.pid. Re-reads state_b/driver.pid every loop.
W=$HOME/oc/fable/whisperft-ctx-20261206; S=$W/state_b; cd $W; . $HOME/oc/fable/gcp_env.sh >/dev/null 2>&1
IDLE=${1:-1800}; SLEEP=${WD_SLEEP:-300}; last=$(date +%s)
echo $$ > $S/watchdog.pid
log(){ echo "$(date +%FT%T) watchdog[$$]: $*" >> logs/driver_b.log; }
stopvm(){ . $S/gpu.env; log "$1 -> stopping $GPU_NAME"; date +%s > $S/gpu_stop_ts; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision_b.log 2>&1; touch $S/WATCHDOG_STOPPED; }
while true; do
  sleep $SLEEP; [ "$(cat $S/watchdog.pid 2>/dev/null)" = "$$" ] || { log "pidfile taken by another watchdog, exiting"; exit 0; }
  [ -f $S/gpu_released.done ] && { log "released, exiting"; exit 0; }
  . $S/gpu.env; DPID=$(cat $S/driver.pid 2>/dev/null)
  if [ -z "$DPID" ] || ! kill -0 $DPID 2>/dev/null; then [ -f $S/DETACHED ] || { stopvm "driver pid ${DPID:-none} gone"; exit 0; }; fi
  loc=$(stat -c %Y logs/driver_b.log $S/driver.hb 2>/dev/null | sort -n | tail -1); loc=${loc:-0}
  rem=$(timeout 60 ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ConnectTimeout=15 $GPU_USER@$GPU_HOST 'cd ~/oc/fable/whisperft-20261206 2>/dev/null && find work ctxb/out -maxdepth 3 -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1' 2>/dev/null | tail -1 | cut -d. -f1); rem=${rem:-0}
  m=$(( loc>rem ? loc : rem )); now=$(date +%s); [ $m -gt $last ] && last=$m
  if [ $((now-last)) -gt $IDLE ]; then stopvm "no progress for $((now-last)) s"; exit 0; fi
done
