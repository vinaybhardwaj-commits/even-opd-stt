#!/bin/bash
# STOPS (never deletes) the GPU VM when (a) the driver process is gone, or (b) nothing on t4 or the VM has changed for 30 min. Runs under setsid nohup next to the driver.
W=$HOME/oc/fable/sttft-v2-20261205; cd $W; export PATH=$HOME/google-cloud-sdk/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa
DPID=$1; IDLE=${2:-1800}; last=$(date +%s)
log(){ echo "$(date +%FT%T) watchdog: $*" >> train_drive.log; }
stopvm(){ . state/gpu.env; log "$1 -> stopping $GPU_NAME"; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1; touch state/WATCHDOG_STOPPED; }
while true; do
  sleep 300; [ -f state/gpu_released.done ] && { log "released, exiting"; exit 0; }
  . state/gpu.env
  if ! kill -0 $DPID 2>/dev/null; then stopvm "driver pid $DPID gone"; exit 0; fi
  loc=$(stat -c %Y train_drive.log 2>/dev/null || echo 0)
  rem=$(timeout 40 ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ConnectTimeout=15 $GPU_USER@$GPU_HOST 'cd ~/oc/fable/sttft-v2-20261205; find logs work data -maxdepth 2 -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1' 2>/dev/null | tail -1 | cut -d. -f1); rem=${rem:-0}
  m=$(( loc>rem ? loc : rem )); now=$(date +%s)
  [ $m -gt $last ] && last=$m
  if [ $((now-last)) -gt $IDLE ]; then stopvm "no log progress for $((now-last)) s"; exit 0; fi
done
