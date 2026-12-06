#!/bin/bash
. ~/oc/fable/gcp_env.sh
D=~/oc/fable/whisperft-ctx-20261206; L=$D/logs/gpu7_up.log
log(){ echo "$(date +%T) $*" >>$L; }
log "machine image from gpu4"
gcloud compute machine-images describe eta-ft-gpu4-img >/dev/null 2>&1 || gcloud compute machine-images create eta-ft-gpu4-img --source-instance eta-ft-gpu4 --source-instance-zone asia-northeast1-a >>$L 2>&1 || log "IMAGE FAIL"
for MT in a2-highgpu-1g a2-ultragpu-1g; do
for z in asia-northeast1-b asia-northeast1-c asia-northeast3-a asia-northeast3-b asia-northeast3-c asia-east1-a asia-east1-b asia-east1-c asia-southeast1-b asia-southeast1-c us-central1-a us-central1-b us-central1-c us-central1-f europe-west4-a europe-west4-b; do
  log "try $MT $z"
  if gcloud compute instances create eta-ft-gpu7 --zone $z --source-machine-image eta-ft-gpu4-img --machine-type $MT --maintenance-policy TERMINATE >>$L 2>&1; then
    IP=$(gcloud compute instances describe eta-ft-gpu7 --zone $z --format="value(networkInterfaces[0].accessConfigs[0].natIP)")
    printf "VM=eta-ft-gpu7\nZONE=%s\nMT=%s\nIP=%s\n" $z $MT $IP > $D/state/gpu7.env; log "GPU7 UP $MT $z $IP"; exit 0; fi
done; done
log "ALL ZONES FAILED"
