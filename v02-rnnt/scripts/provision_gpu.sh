#!/bin/bash
# Rent ONE training GPU. Order of preference (V's grant: E2E "as many as you need"; GCP project clinical-infra, patient audio allowed; GCP VMs are only ever STOPPED, never deleted).
#  1. E2E Networks A100-80GB/H100 (India). BLOCKED as of 4 Dec 2026: API answers 401 (token in Mini ~/.claude/secrets/e2e.txt is rejected; BUILD-GPU2.md says the same on 29 Nov). Probe kept below.
#  2. GCP clinical-infra, asia-south1: a2-ultragpu-1g (A100 80GB) -> a2-highgpu-1g (A100 40GB) -> g2-standard-16 (L4 24GB). Needs a working gcloud login (evenprod config) -- currently expired ("Reauthentication failed").
# Writes state/gpu.env (GPU_HOST, GPU_USER, GPU_KEY, GPU_NAME, GPU_ZONE, GPU_RATE_USD_H) on success. exit 0 ok, 3 = no usable credentials (driver retries every 15 min).
W=~/oc/fable/sttft-v3-20261205; cd $W; mkdir -p state
export PATH=$HOME/google-cloud-sdk/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa
[ -f state/gpu.env ] && { echo "gpu.env exists"; exit 0; }
KEY=$HOME/.ssh/eta_ft_gpu; [ -f $KEY ] || ssh-keygen -q -t ed25519 -N "" -f $KEY -C eta-ft-gpu
PROJ=clinical-infra; NAME=${GPU_VM_NAME:-eta-ft-gpu1}
# --- 1. E2E probe (needs a fresh API key + bearer token from V in ~/.claude/secrets/e2e.txt on the Mini; line 2 key, line 4 token)
if [ -f $HOME/.claude/secrets/e2e.txt ]; then
  K=$(sed -n 2p $HOME/.claude/secrets/e2e.txt); T=$(sed -n 4p $HOME/.claude/secrets/e2e.txt)
  C=$(curl -s -m 20 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $T" "https://api.e2enetworks.com/myaccount/api/v1/nodes/?apikey=$K&location=Delhi")
  echo "E2E probe http $C (200 needed; node creation via the E2E API is not scripted here because the plan ids could not be verified)"
fi
# --- 2. GCP
if ! gcloud compute instances list --project=$PROJ --limit=1 >/dev/null 2>&1; then echo "GCP auth unusable (gcloud reauth needed)"; exit 3; fi
for cfg in "a2-highgpu-1g:nvidia-tesla-a100:3.7"; do   # 5 Dec: A100 40GB only (80GB quota is 0 in every region; a2 does not exist in asia-south1; no L4 fallback per orchestrator); Singapore stocked out -> Tokyo/Seoul/Tel Aviv
  MT=${cfg%%:*}; r=${cfg#*:}; ACC=${r%%:*}; RATE=${r#*:}
  for Z in asia-southeast1-c asia-southeast1-b asia-southeast1-a asia-northeast1-a asia-northeast1-c asia-northeast3-a asia-northeast3-b me-west1-a me-west1-c; do   # a2 has no asia-south1 type (checked 5 Dec): nearest A100 is Singapore, same clinical-infra project
    ACCARG=""; case $MT in a2-ultragpu-1g|a2-highgpu-1g|g2-standard-16) ACCARG="";; esac   # accelerator is bundled in a2/g2 machine types
    if gcloud compute instances create $NAME --project=$PROJ --zone=$Z --machine-type=$MT --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
        --boot-disk-size=600GB --boot-disk-type=pd-ssd --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --labels=purpose=eta-sttft 2>state/gcp_create.err; then
      IP=$(gcloud compute instances describe $NAME --project=$PROJ --zone=$Z --format="get(networkInterfaces[0].accessConfigs[0].natIP)")
      printf "GPU_HOST=%s\nGPU_USER=eta\nGPU_KEY=%s\nGPU_NAME=%s\nGPU_ZONE=%s\nGPU_TYPE=%s\nGPU_RATE_USD_H=%s\nGPU_KIND=gcp\nGPU_T0=%s\n" "$IP" "$KEY" "$NAME" "$Z" "$MT" "$RATE" "$(date +%s)" > state/gpu.env
      echo "created $NAME $MT in $Z ip $IP"; exit 0
    fi; echo "no capacity/failed $MT $Z: $(tail -1 state/gcp_create.err | cut -c1-160)"
  done
done
exit 3
