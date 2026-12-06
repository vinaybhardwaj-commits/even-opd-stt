#!/bin/bash
# STOPS (never deletes) the GPU VM when the driver process is gone, or nothing on t4 or the VM changed for IDLE seconds.
# Re-reads the driver pid from state/driver.pid on every loop (so a relaunched driver is followed). Own pidfile: state/watchdog.pid.
W=${WFT_W:-$HOME/oc/fable/whisperft-20261206}; cd $W; export PATH=$HOME/google-cloud-sdk/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/eta-gcp/clinical-infra-sa.json
IDLE=${1:-1800}; SLEEP=${WD_SLEEP:-300}; DEPTH=${WD_DEPTH:-5}; last=$(date +%s)
echo $$ > state/watchdog.pid
log(){ echo "$(date +%FT%T) watchdog[$$]: $*" >> logs/driver.log; }
stopvm(){ . state/gpu.env; log "$1 -> stopping $GPU_NAME"; date +%s > state/gpu_stop_ts; [ -n "$WD_DRY" ] && { touch state/WATCHDOG_STOPPED; return; }; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1; touch state/WATCHDOG_STOPPED; }
while true; do
  sleep $SLEEP; [ "$(cat state/watchdog.pid 2>/dev/null)" = "$$" ] || { log "pidfile taken by another watchdog, exiting"; exit 0; }
  [ -f state/gpu_released.done ] && { log "released, exiting"; exit 0; }
  . state/gpu.env; DPID=$(cat state/driver.pid 2>/dev/null)
  if [ -z "$DPID" ] || ! kill -0 $DPID 2>/dev/null; then stopvm "driver pid ${DPID:-none} gone"; exit 0; fi
  loc=$(stat -c %Y logs/driver.log state/driver.hb 2>/dev/null | sort -n | tail -1); loc=${loc:-0}
  P="cd $W 2>/dev/null && find logs work out_ho out_ggml data/*.jsonl -maxdepth $DEPTH -type f -printf \"%T@\\n\" 2>/dev/null | sort -n | tail -1"
  if [ "$GPU_HOST" = local ]; then rem=$(bash -c "$P" 2>/dev/null | tail -1 | cut -d. -f1)
  else rem=$(timeout 60 ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ConnectTimeout=15 $GPU_USER@$GPU_HOST "cd ~/oc/fable/whisperft-20261206 2>/dev/null && find logs work out_ho out_ggml data/*.jsonl -maxdepth $DEPTH -type f -printf \"%T@\\n\" 2>/dev/null | sort -n | tail -1" 2>/dev/null | tail -1 | cut -d. -f1); fi; rem=${rem:-0}
  m=$(( loc>rem ? loc : rem )); now=$(date +%s)
  [ $m -gt $last ] && last=$m
  if [ $((now-last)) -gt $IDLE ]; then stopvm "no log progress for $((now-last)) s"; exit 0; fi
done
