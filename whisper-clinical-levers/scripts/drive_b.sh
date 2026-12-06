#!/bin/bash
# Lever B driver on t4 (state in state_b/, independent of the Lever A driver). Resumable (state_b/<step>.done). Launch: setsid nohup bash scripts/drive_b.sh >> logs/driver_b.out 2>&1 < /dev/null &   Stop cleanly: touch state_b/STOP
X=$HOME/oc/fable/whisperft-ctx-20261206; W=$HOME/oc/fable/whisperft-20261206; S=$X/state_b; cd $X; mkdir -p state_b logs out
export PYTHONDONTWRITEBYTECODE=1; . $HOME/oc/fable/gcp_env.sh >/dev/null 2>&1
KEY=$HOME/.ssh/eta_ft_gpu; PROJ=clinical-infra; RD=oc/fable/whisperft-20261206; NEW=eta-ft-gpu7; USD_INR=${USD_INR:-90}; CAP_INR=8000; GUARD_INR=7000; DISK_USD_H=0.25  # 600 GB pd-ssd, billed running or stopped
log(){ echo "$(date +%FT%T) $*" | tee -a logs/driver_b.log; }
done_(){ [ -f $S/$1.done ]; }; mark(){ touch $S/$1.done; log "STEP DONE $1"; }
stopq(){ [ -f $S/STOP ] && { log "STOP file present: asking trainer to stop, then exiting"; [ -f $S/gpu.env ] && gssh "mkdir -p work/runb; touch work/runb/STOP" 2>/dev/null; exit 0; }; }
hb(){ date +%s > $S/driver.hb; }
spend(){ python3 -c "import json,time;open('$X/spend_b.jsonl','a').write(json.dumps({'t':time.strftime('%FT%T'),'inr':$1,'what':'$2','note':'$3'})+'\n')"; }
gssh(){ . $S/gpu.env; ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 $GPU_USER@$GPU_HOST "export PYTHONUTF8=1 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PATH=\$HOME/.local/bin:\$PATH; cd ~/$RD 2>/dev/null; $*"; }
gsync(){ . $S/gpu.env; local t; for t in 1 2 3 4 5; do rsync -aL --partial --timeout=300 --exclude __pycache__ -e "ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30" "$@" && return 0; log "rsync try $t failed: retry in $((t*30)) s"; sleep $((t*30)); done; return 1; }
gpu_cost_inr(){ . $S/gpu.env; T1=${GPU_T1:-$(date +%s)}; python3 -c "print(round(($T1-$GPU_T0-$(cat $S/gpu_stopped_s 2>/dev/null || echo 0))/3600*$GPU_RATE_USD_H*$USD_INR + ($T1-$GPU_T0)/3600*$DISK_USD_H*$USD_INR))" || echo 999999; }
exec 9>$S/driver.lock; flock -n 9 || { echo "drive_b already running"; exit 0; }
log "driver_b start pid $$"; echo $$ > $S/driver.pid; hb
# ---- 1. provision eta-ft-gpu7 (zone sweep; a2-highgpu-1g then a2-ultragpu-1g). Existing gpu7 is reused.
provision(){
  E=$(gcloud compute instances list --project=$PROJ --filter="name=$NEW" --format="value(zone.basename(),machineType.basename(),status)" 2>/dev/null | head -1)
  rate(){ case $1 in a2-highgpu-1g) echo 4.8;; a2-ultragpu-1g) echo 7.0;; esac; }
  writeenv(){ IP=$(gcloud compute instances describe $NEW --zone=$2 --project=$PROJ --format="get(networkInterfaces[0].accessConfigs[0].natIP)")
    printf "GPU_HOST=%s\nGPU_USER=eta\nGPU_KEY=%s\nGPU_NAME=%s\nGPU_ZONE=%s\nGPU_TYPE=%s\nGPU_RATE_USD_H=%s\nGPU_KIND=gcp\nGPU_T0=%s\n" "$IP" "$KEY" "$NEW" "$2" "$3" "$(rate $3)" "$(date +%s)" > $S/gpu.env; }
  if [ -n "$E" ]; then set -- $E; [ "$3" = RUNNING ] || gcloud compute instances start $NEW --zone=$1 --project=$PROJ >> logs/provision_b.log 2>&1 || return 3; writeenv x $1 $2; return 0; fi
  for MT in a2-highgpu-1g a2-ultragpu-1g; do
    for Z in asia-northeast1-b asia-northeast1-c asia-northeast3-a asia-northeast3-b asia-northeast3-c asia-east1-a asia-east1-b asia-east1-c us-central1-a us-central1-b us-central1-c us-central1-f europe-west4-a europe-west4-b; do
      stopq
      if gcloud compute instances create $NEW --project=$PROJ --zone=$Z --machine-type=$MT --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
          --boot-disk-size=600GB --boot-disk-type=pd-ssd --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --labels=purpose=eta-whisperft-leverb 2>$S/gcp_create.err >> logs/provision_b.log; then
        writeenv x $Z $MT; log "created $NEW $MT in $Z"; return 0; fi
      log "no $MT in $Z: $(grep -m1 -oE 'ZONE_RESOURCE_POOL_EXHAUSTED|QUOTA_EXCEEDED|[Qq]uota[^.]*|does not exist[^.]*' $S/gcp_create.err | head -1 | cut -c1-100)"
    done
  done; return 3; }
until done_ gpu; do stopq; provision && mark gpu || { log "no GPU in any zone; retry in 5 min"; touch $S/NEEDS_GPU; hb; sleep 300; }; done; rm -f $S/NEEDS_GPU
. $S/gpu.env; log "GPU $GPU_NAME $GPU_TYPE $GPU_ZONE $GPU_HOST rate USD $GPU_RATE_USD_H/h (list price, UNVERIFIED)"; spend 0 gpu_rental_start "$GPU_NAME $GPU_TYPE $GPU_ZONE rate USD $GPU_RATE_USD_H/h UNVERIFIED"
stop_vm(){ . $S/gpu.env; log "stopping $GPU_NAME (trap/exit)"; date +%s > $S/gpu_stop_ts; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=$PROJ >> logs/provision_b.log 2>&1; }
ensure_vm_up(){ . $S/gpu.env; st=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=$PROJ --format="get(status)" 2>/dev/null)
  if [ "$st" != "RUNNING" ]; then log "ensure_vm_up: $GPU_NAME is $st: starting"
    for t in 1 2 3 4 5; do gcloud compute instances start $GPU_NAME --zone=$GPU_ZONE --project=$PROJ >> logs/provision_b.log 2>&1 && break; sleep 30; done
    if [ -f $S/gpu_stop_ts ]; then echo $(( $(cat $S/gpu_stopped_s 2>/dev/null || echo 0) + $(date +%s) - $(cat $S/gpu_stop_ts) )) > $S/gpu_stopped_s; rm -f $S/gpu_stop_ts; fi
    IP=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=$PROJ --format="get(networkInterfaces[0].accessConfigs[0].natIP)"); [ -n "$IP" ] && sed -i "s/^GPU_HOST=.*/GPU_HOST=$IP/" $S/gpu.env; rm -f $S/WATCHDOG_STOPPED; fi
  . $S/gpu.env; ok=0; for i in $(seq 1 60); do gssh "echo up" >/dev/null 2>&1 && { ok=1; break; }; sleep 15; done
  [ $ok = 1 ] || { log "ensure_vm_up: ssh to $GPU_HOST failed"; exit 4; }
  gssh "mkdir -p \$HOME/$RD/ctxb/scripts \$HOME/$RD/ctxb/out" >/dev/null 2>&1; gsync scripts/ $GPU_USER@$GPU_HOST:$RD/ctxb/scripts/ >/dev/null || { log "ensure_vm_up: script sync failed"; exit 4; }; hb; }
remote_busy(){ gssh 'for p in work/b_*.pid; do [ -f "$p" ] && kill -0 $(cat "$p") 2>/dev/null && { echo busy; exit 0; }; done' 2>/dev/null | grep -q busy; }
on_exit(){ rc=$?; [ -f $S/gpu.env ] && ! done_ gpu_released || return
  if [ "$rc" != 3 ] && remote_busy; then log "driver exit rc=$rc with a remote job alive: VM LEFT RUNNING (watchdog idle rule stops it)"; touch $S/DETACHED; return; fi
  log "driver exit rc=$rc before GPU release"; stop_vm; }
trap on_exit EXIT
op=$(cat $S/watchdog.pid 2>/dev/null); [ -n "$op" ] && grep -q watchdog_b /proc/$op/cmdline 2>/dev/null && { log "killing old watchdog $op"; kill $op; }
(setsid nohup bash scripts/watchdog_b.sh 1800 >> logs/watchdog_b.log 2>&1 < /dev/null 9>&- &)
ensure_vm_up; log "watchdog pid $(cat $S/watchdog.pid 2>/dev/null)"; gssh "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" | tee -a logs/driver_b.log
# ---- 2. ship + env
if ! done_ ship; then ensure_vm_up
  gssh "mkdir -p \$HOME/$RD/data \$HOME/$RD/work \$HOME/$RD/scripts \$HOME/$RD/logs \$HOME/$RD/ctxb/out" && gsync $W/scripts/gpu_env_setup.sh $GPU_USER@$GPU_HOST:$RD/scripts/ && \
  gsync $W/data/train_final.jsonl $W/data/dev_final.jsonl $W/data/heldout_eval.jsonl $W/data/heldout_uids.txt $W/data/heldout_patients.txt $W/data/ls_clean $HOME/oc/fable/nextevent-v2-20261205/heldout600.tsv $GPU_USER@$GPU_HOST:$RD/data/ && \
  gsync $X/out/prompts.json $GPU_USER@$GPU_HOST:$RD/ctxb/ && gsync $W/out/hf_best_fp16/ $GPU_USER@$GPU_HOST:$RD/work/init_best_fp16/ && \
  gsync $W/data/audio_ho $GPU_USER@$GPU_HOST:$RD/data/ && gsync $W/data/audio $GPU_USER@$GPU_HOST:$RD/data/ && \
  log "remote wav count: $(gssh "find data/audio -name '*.wav' | wc -l") local: $(find $W/data/audio -name '*.wav' | wc -l)" && mark ship || { log "ship failed"; exit 1; }; fi
if ! done_ env; then ensure_vm_up; gssh "bash scripts/gpu_env_setup.sh" >> logs/gpu_env_b.log 2>&1; grep GPU_ENV_OK logs/gpu_env_b.log | tail -1 | grep -q " True NVIDIA" && { grep GPU_ENV_OK logs/gpu_env_b.log | tail -1 | tee -a logs/driver_b.log; mark env; } || { log "env failed"; exit 1; }; fi
rjob(){ n=$1; ensure_vm_up; . $S/gpu.env; gssh "$EXTRA bash ctxb/scripts/launch_b.sh $n" >> logs/driver_b.log
  while true; do stopq; hb; r=$(gssh "grep -E 'JOB_OK|JOB_FAIL' work/b_$n.log | tail -1" 2>/dev/null)
    [ -n "$r" ] && break
    st=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=$PROJ --format="get(status)" 2>/dev/null)
    if [ -n "$st" ] && [ "$st" != RUNNING ]; then log "VM $st during $n: restarting"; ensure_vm_up; [ "$n" = train ] && gssh "[ -d work/runb ] && mv work/runb work/runb.dead.\$(date +%s)"; gssh "$EXTRA bash ctxb/scripts/launch_b.sh $n" >> logs/driver_b.log; continue; fi
    c=$(( $(gpu_cost_inr) )); [ "$c" -gt $CAP_INR ] && { log "HARD CAP INR $c > $CAP_INR: exiting (trap stops VM)"; exit 3; }
    [ "$c" -gt $GUARD_INR ] && { log "GPU SPEND INR $c > $GUARD_INR guard: asking trainer to stop"; gssh "mkdir -p work/runb; touch work/runb/STOP"; }
    log "poll $n: $(gssh "tail -qn1 work/b_$n.log | cut -c1-200" 2>/dev/null) (gpu INR $c)"; hb; sleep ${POLL:-240}; done
  log "remote job $n: $r"; case "$r" in JOB_OK*) return 0;; *) return 1;; esac; }
if ! done_ smoke; then rjob smoke && gssh "grep -q 'device cuda' work/smoke_b/train.log && grep SMOKE_OK work/smoke_b/train.log" | tee -a logs/driver_b.log && mark smoke || { log "GPU smoke failed"; exit 1; }; fi
if ! done_ train; then
  POLL=240 rjob train && mark train || { if gssh "grep -c 'out of memory' work/b_train.log" 2>/dev/null | grep -qv "^0"; then log "OOM: retry bs 8 accum 4"; gssh "mv work/runb work/runb.oom.\$(date +%s); mv work/b_train.log work/b_train.log.oom; mv work/b_train.pid work/b_train.pid.oom"; EXTRA="BS=8 ACC=4" POLL=240 rjob train && mark train; fi; }
  done_ train || { log "training failed"; exit 1; }; gssh "cat work/runb/TRAIN_SUMMARY.json" | tee -a logs/driver_b.log | head -40; fi
if ! done_ heldout; then POLL=180 rjob heldout && mark heldout || { log "heldout decode failed"; exit 1; }; fi
if ! done_ pull; then ensure_vm_up; mkdir -p out/lever_b/model_best_fp16 out/lever_b/run
  gsync $GPU_USER@$GPU_HOST:$RD/ctxb/out/b_a0.jsonl $GPU_USER@$GPU_HOST:$RD/ctxb/out/b_a1.jsonl out/ && \
  gsync $GPU_USER@$GPU_HOST:$RD/work/runb/evals.jsonl $GPU_USER@$GPU_HOST:$RD/work/runb/train.log $GPU_USER@$GPU_HOST:$RD/work/runb/best.json $GPU_USER@$GPU_HOST:$RD/work/runb/TRAIN_SUMMARY.json out/lever_b/run/ && \
  gssh "venv/bin/python -B -c \"import torch;from transformers import WhisperForConditionalGeneration as M;m=M.from_pretrained('work/runb/best',torch_dtype=torch.float16);m.save_pretrained('work/runb/best_fp16',safe_serialization=True)\" && cp work/runb/best/*.json work/runb/best/*.txt work/runb/best_fp16/ && ls work/runb/best_fp16/merges.txt work/runb/best_fp16/model.safetensors" && \
  gsync $GPU_USER@$GPU_HOST:$RD/work/runb/best_fp16/ out/lever_b/model_best_fp16/ && \
  [ "$(gssh "sha256sum work/runb/best_fp16/model.safetensors" | cut -d" " -f1)" = "$(sha256sum out/lever_b/model_best_fp16/model.safetensors | cut -d" " -f1)" ] && \
  $W/venv/bin/python -B -c "from transformers import WhisperForConditionalGeneration as M, WhisperProcessor as P, WhisperTokenizer as T, WhisperFeatureExtractor as F;import os;p='out/lever_b/model_best_fp16';need=['merges.txt','vocab.json','normalizer.json','added_tokens.json','special_tokens_map.json','tokenizer_config.json','preprocessor_config.json','generation_config.json','config.json','model.safetensors'];miss=[x for x in need if not os.path.exists(os.path.join(p,x))];assert not miss,miss;M.from_pretrained(p);P.from_pretrained(p);T.from_pretrained(p);F.from_pretrained(p);print('PULL_VERIFIED')" | tee -a logs/driver_b.log | grep -q PULL_VERIFIED && mark pull || { log "pull failed"; exit 1; }; fi
# scoring is done by scripts/score_all.sh after Lever A and B decodes both exist
while [ -f $S/driver_a.pid ] && kill -0 $(cat $S/driver_a.pid) 2>/dev/null && [ ! -f $S/STOP_A ]; do log "waiting for Lever A decodes before release"; hb; sleep 120; c=$(( $(gpu_cost_inr) )); [ "$c" -gt $CAP_INR ] && exit 3; done
if ! done_ gpu_released; then export GPU_T1=$(date +%s); C=$(gpu_cost_inr); gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=$PROJ >> logs/provision_b.log 2>&1
  gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=$PROJ --format="get(status)" >> logs/provision_b.log 2>&1; spend $C gpu_rental_total "$GPU_NAME stopped (never deleted); list-price estimate"; log "GPU released (stopped); estimate INR $C"; touch $S/gpu_released.done; mark gpu_released; fi
log "LEVER_B_GPU_DONE"; rm -f $S/driver.pid
