#!/bin/bash
. ~/oc/fable/gcp_env.sh
D=~/oc/fable/whisperft-ctx-20261206; L=$D/logs/gpu7_up.log; KEY=~/.ssh/eta_ft_gpu
log(){ echo "$(date +%T) $*" >>$L; }
for MT in a2-highgpu-1g a2-ultragpu-1g; do
for z in asia-northeast1-b asia-northeast1-c asia-northeast3-a asia-northeast3-b asia-northeast3-c asia-east1-a asia-east1-b asia-east1-c asia-southeast1-b asia-southeast1-c us-central1-a us-central1-b us-central1-c us-central1-f europe-west4-a europe-west4-b; do
  log "try $MT $z"
  if gcloud compute instances create eta-ft-gpu7 --project=clinical-infra --zone=$z --machine-type=$MT --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release --boot-disk-size=600GB --boot-disk-type=pd-ssd --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --scopes=cloud-platform >>$L 2>&1; then
    log "GPU7 UP $MT $z"; exit 0; fi
done; done
log "ALL ZONES FAILED"
