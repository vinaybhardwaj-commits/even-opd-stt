. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
ensure_vm; . state/gpu.env; R=oc/fable/sttft-v3-20261205
mkdir -p out; gsync $GPU_USER@$GPU_HOST:$R/work/winner.pt out/stageA_winner.pt || exit 1
gsync $GPU_USER@$GPU_HOST:$R/work/rnnt_best.pt out/rnnt_heads_best.pt || exit 1
export GPU_T1=$(date +%s); C=$(gpu_cost_inr)
gssh "sudo shutdown -h +1" ; sleep 90
gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1
gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format='get(status)' >> logs/provision.log 2>&1
spend $C gpu_rental_total "$GPU_NAME stopped (never deleted); est from list price"
touch state/gpu_released.done; log "GPU released (stopped); rental estimate INR $C"
