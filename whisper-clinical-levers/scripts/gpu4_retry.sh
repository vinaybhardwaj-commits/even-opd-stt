#!/bin/bash
# retry starting eta-ft-gpu4 every 120s for up to 6h; stops if the lane claims another GPU
. ~/oc/fable/gcp_env.sh
D=~/oc/fable/whisperft-ctx-20261206; L=$D/logs/gpu4_retry.log
for i in $(seq 1 180); do
  [ -f $D/state/gpu_claimed ] && { echo "$(date +%T) gpu_claimed by lane, exit" >>$L; exit 0; }
  if gcloud compute instances start eta-ft-gpu4 --zone asia-northeast1-a >>$L 2>&1; then
    echo "$(date +%T) GPU4 UP" >>$L; touch $D/state/gpu4_up; exit 0; fi
  echo "$(date +%T) try $i stockout" >>$L; sleep 120
done
