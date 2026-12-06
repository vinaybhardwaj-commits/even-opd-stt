#!/bin/bash
# Provision ONE training GPU. Order: (1) NEW VM eta-ft-gpu4 (created by us; same image family/disk/metadata as sttft-v2): a2-highgpu-1g, then a2-ultragpu-1g, then g2-standard-16 (L4 24GB),
# each across asia-northeast1-{a,b,c}, asia-northeast3, asia-east1, us-central1; (2) fallbacks: start stopped eta-ft-gpu2 then eta-ft-gpu1. NEVER eta-ft-gpu3, eta-ddi-*, eta-cut-*; VMs are only stopped, never deleted.
# Writes state/gpu.env. exit 0 ok, 3 = nothing available / no credentials (driver retries every 10 min).
W=$HOME/oc/fable/whisperft-20261206; cd $W; mkdir -p state
export PATH=$HOME/google-cloud-sdk/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/eta-gcp/clinical-infra-sa.json
[ -f state/gpu.env ] && { echo "gpu.env exists"; exit 0; }
mkdir state/prov.lock 2>/dev/null || { echo "another provisioning run holds state/prov.lock"; exit 3; }
trap 'rmdir state/prov.lock 2>/dev/null' EXIT
KEY=$HOME/.ssh/eta_ft_gpu; PROJ=clinical-infra; N4=eta-ft-gpu4
gcloud compute instances list --project=$PROJ --limit=1 >/dev/null 2>&1 || { echo "GCP auth unusable"; exit 3; }
rate_of(){ case $1 in a2-highgpu-1g) echo 4.8;; a2-ultragpu-1g) echo 7.0;; g2-standard-16) echo 1.2;; esac; }   # USD/h, conservative list-price estimates, UNVERIFIED
writeenv(){ # name zone type
  IP=$(gcloud compute instances describe $1 --zone=$2 --project=$PROJ --format="get(networkInterfaces[0].accessConfigs[0].natIP)")
  printf "GPU_HOST=%s\nGPU_USER=eta\nGPU_KEY=%s\nGPU_NAME=%s\nGPU_ZONE=%s\nGPU_TYPE=%s\nGPU_RATE_USD_H=%s\nGPU_KIND=gcp\nGPU_T0=%s\n" "$IP" "$KEY" "$1" "$2" "$3" "$(rate_of $3)" "$(date +%s)" > state/gpu.env; echo "READY $1 $3 $2 ip $IP rate $(rate_of $3)"; }
# 0. a gpu4 we created earlier (stopped or running) is reused
E=$(gcloud compute instances list --project=$PROJ --filter="name=$N4" --format="value(zone.basename(),machineType.basename(),status)" 2>/dev/null | head -1)
if [ -n "$E" ]; then set -- $E; Z=$1; MT=$2; ST=$3; [ "$ST" = RUNNING ] || gcloud compute instances start $N4 --zone=$Z --project=$PROJ 2>state/gcp_start.err || { echo "gpu4 start failed"; exit 3; }; writeenv $N4 $Z $MT; exit 0; fi
# 1. create gpu4
ZONES="asia-northeast1-a asia-northeast1-b asia-northeast1-c asia-northeast3-a asia-northeast3-b asia-northeast3-c asia-east1-a asia-east1-b asia-east1-c us-central1-a us-central1-b us-central1-c us-central1-f"
for MT in a2-highgpu-1g a2-ultragpu-1g g2-standard-16; do
  for Z in $ZONES; do
    if gcloud compute instances create $N4 --project=$PROJ --zone=$Z --machine-type=$MT --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
        --boot-disk-size=600GB --boot-disk-type=pd-ssd --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --labels=purpose=eta-whisperft 2>state/gcp_create.err; then
      writeenv $N4 $Z $MT; exit 0
    fi; echo "$(date +%T) no $MT in $Z: $(grep -m1 -oE 'ZONE_RESOURCE_POOL_EXHAUSTED|QUOTA_EXCEEDED|Quota[^.]*|was not found|does not exist[^.]*' state/gcp_create.err | head -1 | cut -c1-120)"
  done
done
# 2. later fallbacks: stopped gpu2 / gpu1 (a2-highgpu-1g)
for cfg in "eta-ft-gpu2:asia-southeast1-a" "eta-ft-gpu1:asia-southeast1-c"; do
  NAME=${cfg%%:*}; Z=${cfg#*:}
  ST=$(gcloud compute instances describe $NAME --zone=$Z --project=$PROJ --format="get(status)" 2>/dev/null)
  [ "$ST" = "TERMINATED" ] || { echo "$NAME status $ST: skipping"; continue; }
  gcloud compute instances start $NAME --zone=$Z --project=$PROJ 2>state/gcp_start.err && { writeenv $NAME $Z a2-highgpu-1g; exit 0; }
  echo "start failed for $NAME: $(grep -m1 -oE 'ZONE_RESOURCE_POOL_EXHAUSTED' state/gcp_start.err)"
done
exit 3
