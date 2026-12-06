#!/bin/bash
# stops (never deletes) the GPU VM when the driver pid is gone or nothing under logs/ out/ changed for IDLE s. pidfile state/watchdog.pid
W=$HOME/oc/fable/unified-v04-20261206; cd $W; export PATH=$HOME/google-cloud-sdk/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa
IDLE=${1:-2700}; echo $$ > state/watchdog.pid; trap 'rm -f state/watchdog.pid' EXIT; last=$(date +%s)
while true; do sleep 300; [ -f state/gpu_released.done ] && exit 0; . state/gpu.env
 p=$(cat state/driver.pid 2>/dev/null); if ! kill -0 $p 2>/dev/null; then sleep 90; p=$(cat state/driver.pid 2>/dev/null); kill -0 $p 2>/dev/null || { gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >>logs/provision.log 2>&1; exit 0; }; fi
 m=$(find logs out -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1); [ -n "$m" ] && [ $m -gt $last ] && last=$m
 [ $(( $(date +%s)-last )) -gt $IDLE ] && { gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >>logs/provision.log 2>&1; exit 0; }
done
