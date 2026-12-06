. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# GPU node. Preferred: the existing VM in state/gpu.env (eta-ft-gpu3, STOPPED never deleted). If it cannot start in 3 tries (A100 stockout), sweep zones for a NEW VM eta-ft-gpu5 (a2-highgpu-1g, then a2-ultragpu-1g) and rewrite state/gpu.env so ensure_vm, the watchdog and the driver trap follow it. gcloud config etasa only.
[ -f state/gpu.env ] || { cp $HOME/oc/fable/sttft-v2-20261205/state/gpu.env state/gpu.env; sed -i "s/^GPU_T0=.*/GPU_T0=$(date +%s)/" state/gpu.env; }
. state/gpu.env; PROJ=clinical-infra; KEY=$HOME/.ssh/eta_ft_gpu
vst(){ gcloud compute instances describe $1 --zone=$2 --project=$PROJ --format='get(status)' 2>>logs/provision.log; }
ST=$(vst $GPU_NAME $GPU_ZONE); log "VM $GPU_NAME ($GPU_ZONE) status $ST"
if [ "$ST" != RUNNING ]; then
  ok=0; for t in 1 2 3; do gcloud compute instances start $GPU_NAME --zone=$GPU_ZONE --project=$PROJ >> logs/provision.log 2>&1 && { ok=1; break; }; log "VM start try $t failed (stockout?)"; sleep 15; done
  if [ $ok = 0 ]; then
    log "GPU: $GPU_NAME will not start; sweeping zones for a new VM eta-ft-gpu5"
    NEW=eta-ft-gpu5; made=0
    for pass in $(seq 1 40); do
      for cfg in a2-highgpu-1g:3.7 a2-ultragpu-1g:5.1; do MT=${cfg%%:*}; RATE=${cfg#*:}
        for Z in asia-northeast1-a asia-northeast1-b asia-northeast3-a asia-northeast3-b asia-northeast3-c asia-east1-a asia-east1-b asia-east1-c us-central1-a us-central1-b us-central1-c us-central1-f europe-west4-a europe-west4-b; do
          stopq75
          if gcloud compute instances create $NEW --project=$PROJ --zone=$Z --machine-type=$MT --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
              --boot-disk-size=600GB --boot-disk-type=pd-ssd --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --labels=purpose=eta-sttft 2>state/gcp_create.err; then
            IP=$(gcloud compute instances describe $NEW --project=$PROJ --zone=$Z --format='get(networkInterfaces[0].accessConfigs[0].natIP)')
            cp state/gpu.env state/gpu.env.gpu3_prev
            printf "GPU_HOST=%s\nGPU_USER=eta\nGPU_KEY=%s\nGPU_NAME=%s\nGPU_ZONE=%s\nGPU_TYPE=%s\nGPU_RATE_USD_H=%s\nGPU_KIND=gcp\nGPU_T0=%s\n" "$IP" "$KEY" "$NEW" "$Z" "$MT" "$RATE" "$(date +%s)" > state/gpu.env.new && mv state/gpu.env.new state/gpu.env
            log "GPU: created $NEW $MT in $Z ip $IP"; made=1; break 3
          fi; log "no capacity $MT $Z: $(tail -1 state/gcp_create.err | cut -c1-110)"
        done
      done
      log "GPU sweep pass $pass found nothing; sleeping 60 s"; sleep 60
    done
    [ $made = 1 ] || { log "GPU sweep gave up after 40 passes"; exit 1; }
  fi
fi
. state/gpu.env
NIP=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=$PROJ --format='get(networkInterfaces[0].accessConfigs[0].natIP)'); [ -n "$NIP" ] || exit 1
sed -i "s/^GPU_HOST=.*/GPU_HOST=$NIP/" state/gpu.env; . state/gpu.env
for i in $(seq 1 60); do gssh "echo up" >/dev/null 2>&1 && break; sleep 15; done
for i in $(seq 1 40); do gssh "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h ~ | tail -1" && break; sleep 30; done
gssh "nvidia-smi -L" || exit 1
spend 0 gpu_rental_start "$GPU_NAME $GPU_TYPE $GPU_ZONE rate USD $GPU_RATE_USD_H/h (UNVERIFIED list price)"
start_wd   # kills any old watchdog via state/watchdog.pid, starts one that re-reads state/driver.pid every loop
log "GPU node $GPU_NAME up at $GPU_HOST ($GPU_ZONE $GPU_TYPE); watchdog (pidfile state/watchdog.pid, idle limit 45 min)"
