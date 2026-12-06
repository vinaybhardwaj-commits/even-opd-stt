#!/bin/bash
# unified v0.4 driver. Launch: setsid nohup bash scripts/drive.sh >> logs/driver.out 2>&1 < /dev/null &   Stop: touch state/STOP
W=$HOME/oc/fable/unified-v04-20261206; cd $W; mkdir -p state logs out
export PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/google-cloud-sdk/bin:$HOME/.local/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/eta-gcp/clinical-infra-sa.json GOOGLE_CLOUD_PROJECT=clinical-infra
PY=$HOME/oc/fable/sttft-v3-20261205/venv/bin/python; NI="nice -n 10"; USD_INR=85; CAP_INR=30000; WFT=$HOME/oc/fable/whisperft-20261206; PROJ=clinical-infra; KEY=$HOME/.ssh/eta_ft_gpu
log(){ echo "$(date +%FT%T) $*" | tee -a logs/driver.log; }; done_(){ [ -f state/$1.done ]; }; mark(){ touch state/$1.done; log "STEP DONE $1"; }
stopq(){ [ -f state/STOP ] && { log "STOP present, exiting"; exit 0; }; return 0; }; hb(){ date +%s > state/driver.hb; }
exec 9>state/driver.lock; flock -n 9 || { echo "another driver running"; exit 0; }; echo $$ > state/driver.pid; log "driver start pid $$"
spend(){ python3 -c "import json,time,sys;open('spend.jsonl','a').write(json.dumps({'t':time.strftime('%FT%T'),'inr':float(sys.argv[1]),'what':sys.argv[2],'note':sys.argv[3]})+'\n')" "$@"; }
gssh(){ . state/gpu.env; ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 $GPU_USER@$GPU_HOST "export PYTHONUTF8=1 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1; $*"; }
cost_inr(){ . state/gpu.env; python3 -c "import time;print(round((time.time()-$GPU_T0)/3600*$GPU_RATE_USD_H*$USD_INR))"; }
wd_alive(){ local p; p=$(cat state/watchdog.pid 2>/dev/null); [ -n "$p" ] && kill -0 $p 2>/dev/null; }
start_wd(){ wd_alive && return; (setsid nohup bash scripts/watchdog.sh 2700 >> logs/watchdog.log 2>&1 < /dev/null 9>&- &); sleep 2; wd_alive && log "watchdog pid $(cat state/watchdog.pid)" || log "WARNING watchdog not started"; }
stop_vm(){ [ -f state/gpu.env ] || return; . state/gpu.env; log "stopping $GPU_NAME"; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=$PROJ >> logs/provision.log 2>&1; }
trap 'rc=$?; if [ -f state/gpu.env ] && ! done_ gpu_released; then if [ -f state/CAP_STOP ] || [ -f state/STOP ]; then log "driver exit rc=$rc (cap/stop) stopping VM"; stop_vm; else log "driver exit rc=$rc before release: VM LEFT RUNNING for resume (policy 06-Dec: never release a GPU mid-run)"; fi; fi; rm -f state/driver.pid' EXIT
vst(){ gcloud compute instances describe $1 --zone=$2 --project=$PROJ --format='get(status)' 2>>logs/provision.log; }
ensure_vm(){ . state/gpu.env; local ST i NIP; ST=$(vst $GPU_NAME $GPU_ZONE)
  if [ "$ST" != RUNNING ]; then log "ensure_vm: $GPU_NAME is '$ST', starting"; for i in $(seq 1 45); do stopq; gcloud compute instances start $GPU_NAME --zone=$GPU_ZONE --project=$PROJ >>logs/provision.log 2>&1 && break; sleep 60; done
    NIP=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=$PROJ --format='get(networkInterfaces[0].accessConfigs[0].natIP)'); [ -n "$NIP" ] || exit 1; sed -i "s/^GPU_HOST=.*/GPU_HOST=$NIP/" state/gpu.env; fi
  for i in $(seq 1 40); do gssh "echo up" >/dev/null 2>&1 && break; sleep 15; done; gssh "nvidia-smi -L" >/dev/null || { log "ensure_vm: no GPU"; exit 1; }; start_wd; }
# ---- 1 CPU data
if ! done_ data; then stopq; log "building manifest"; $NI $PY -B scripts/build_data.py > logs/build_data.log 2>&1 && grep -q BUILD_DATA_DONE logs/build_data.log && mark data || { log "build_data failed"; exit 1; }; fi; hb
if ! done_ spm; then stopq; $NI $PY -B scripts/spm_latin.py > logs/spm.log 2>&1 && grep -q SPM_DONE logs/spm.log && mark spm || { log "spm failed"; exit 1; }; fi; hb
if ! done_ smoke_w; then $NI $PY -B scripts/smoke_whisper.py > logs/smoke_whisper.log 2>&1; grep -q SMOKE_WHISPER_OK logs/smoke_whisper.log && mark smoke_w || log "smoke_whisper FAILED see logs"; fi
if ! done_ smoke_c; then $NI $PY -B scripts/smoke_ctc.py > logs/smoke_ctc.log 2>&1; grep -q SMOKE_CTC_OK logs/smoke_ctc.log && mark smoke_c || log "smoke_ctc FAILED see logs"; fi; hb
# ---- 2 wait for whisperft (gpu4) to finish and release
until [ -f $WFT/state/gpu_released.done ] || [ -f state/NOWAIT ]; do stopq; hb; sleep 120; done; log "whisperft released gpu4"
# ---- 3 pick GPU: gpu4 if released, else sweep for eta-ft-gpu6
if [ ! -f state/gpu.env ]; then
  if [ "$(vst eta-ft-gpu4 asia-northeast1-a)" = TERMINATED ]; then sed "s/^GPU_T0=.*/GPU_T0=$(date +%s)/" $WFT/state/gpu.env > state/gpu.env; log "using eta-ft-gpu4"
  else NEW=eta-ft-gpu6; made=0
    for pass in $(seq 1 40); do for cfg in a2-highgpu-1g:3.7 a2-ultragpu-1g:5.1; do MT=${cfg%%:*}; RATE=${cfg#*:}
      for Z in asia-northeast1-a asia-northeast1-b asia-northeast3-a asia-northeast3-b asia-northeast3-c asia-east1-a asia-east1-b asia-east1-c us-central1-a us-central1-b us-central1-c us-central1-f europe-west4-a europe-west4-b; do stopq
        if gcloud compute instances create $NEW --project=$PROJ --zone=$Z --machine-type=$MT --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release --boot-disk-size=600GB --boot-disk-type=pd-ssd --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --labels=purpose=eta-sttft 2>state/gcp_create.err; then
          IP=$(gcloud compute instances describe $NEW --project=$PROJ --zone=$Z --format='get(networkInterfaces[0].accessConfigs[0].natIP)')
          printf "GPU_HOST=%s\nGPU_USER=eta\nGPU_KEY=%s\nGPU_NAME=%s\nGPU_ZONE=%s\nGPU_TYPE=%s\nGPU_RATE_USD_H=%s\nGPU_KIND=gcp\nGPU_T0=%s\n" "$IP" "$KEY" "$NEW" "$Z" "$MT" "$RATE" "$(date +%s)" > state/gpu.env; made=1; break 3; fi; log "no capacity $MT $Z"; done; done; sleep 60; hb; done
    [ $made = 1 ] || { log "sweep gave up"; exit 1; }; fi; fi
ensure_vm; spend 0 gpu_rental_start "$(. state/gpu.env; echo $GPU_NAME $GPU_TYPE $GPU_ZONE)"
# ---- 4 ship (rsync -aL + md5 verify), env, load check, train, decode, pull, release
RD=oc/fable/unified-v04-20261206; HFS=$(ls -d $HOME/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/* | head -1); V3L=$HOME/oc/fable/sttft-v3-20261205
gsync(){ . state/gpu.env; rsync -aL --partial -e "ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30" "$@"; }
rjob(){ n=$1; ensure_vm; gssh "bash $RD/scripts/launch_job.sh $n" >> logs/driver.log
  while true; do stopq; hb; r=$(gssh "grep -E 'JOB_OK|JOB_FAIL' $RD/work/$n.log | tail -1" 2>/dev/null); [ -n "$r" ] && break
    st=$(vst $GPU_NAME $GPU_ZONE); if [ -n "$st" ] && [ "$st" != RUNNING ]; then log "VM $st during $n: ensure_vm + relaunch"; ensure_vm; gssh "bash $RD/scripts/launch_job.sh $n" >> logs/driver.log; continue; fi
    c=$(cost_inr); [ "$c" -gt $CAP_INR ] && { log "HARD CAP INR $c > $CAP_INR: exiting (trap stops the VM)"; touch state/CAP_STOP; exit 3; }
    [ "$c" -gt 27000 ] && { log "GPU spend INR $c > 27000: asking trainers to stop"; gssh "touch $RD/work/STOP"; }
    log "poll $n: $(gssh "tail -qn1 $RD/work/$n.log | cut -c1-160" 2>/dev/null) (gpu INR $c)"; hb; sleep 240; done
  log "remote job $n: $r"; case "$r" in JOB_OK*) return 0;; *) return 1;; esac; }
if ! done_ dl_heldout; then until grep -q DL_DONE logs/dl_heldout.log 2>/dev/null; do stopq; sleep 30; done; $NI $PY -B scripts/mk_filelist.py > logs/mk_filelist.log 2>&1 && mark dl_heldout || { log "mk_filelist failed"; exit 1; }; fi
if ! done_ ship; then ensure_vm; stopq
  gssh "mkdir -p $RD/{scripts,data,logs,work,out,state,v3/scripts,v3/data/base,v3/data/hfsnap/assets}" && \
  gsync scripts/ $GPU_USER@$GPU_HOST:$RD/scripts/ && gsync data/train.jsonl data/dev.jsonl data/latin_spm.model data/latin_spm.vocab data/heldout_572.txt data/heldout600.tsv $GPU_USER@$GPU_HOST:$RD/data/ && gsync state/files.txt $GPU_USER@$GPU_HOST:$RD/state/ && \
  gsync $V3L/scripts/ $GPU_USER@$GPU_HOST:$RD/v3/scripts/ && gsync $V3L/data/base/ $GPU_USER@$GPU_HOST:$RD/v3/data/base/ && gsync $V3L/data/base/vocab.json $V3L/data/base/language_masks.json $HFS/assets/preprocessor.ts $GPU_USER@$GPU_HOST:$RD/v3/data/hfsnap/assets/ && \
  ok=0; for t in $(seq 1 30); do gsync --files-from=state/files.txt $HOME/ $GPU_USER@$GPU_HOST:/home/$GPU_USER/ && { ok=1; break; }; log "ship rsync attempt $t failed, retry in 20s"; sleep 20; ensure_vm; done; [ $ok = 1 ] || { log "ship rsync failed 30x"; exit 1; }
  a=$(cd $HOME; xargs -a $W/state/files.txt -d '\n' stat -L -c '%s %n' | sort | md5sum | cut -d' ' -f1); b=$(gssh "cd ~; xargs -a $RD/state/files.txt -d '\\n' stat -L -c '%s %n' | sort | md5sum" | cut -d' ' -f1)
  [ "$a" = "$b" ] || { log "SHIP SIZE-MANIFEST MISMATCH $a vs $b"; exit 1; }
  sa=$(cd $HOME; awk 'NR%400==1' $W/state/files.txt | xargs -d '\n' md5sum | md5sum | cut -d' ' -f1); sb=$(gssh "cd ~; awk 'NR%400==1' $RD/state/files.txt | xargs -d '\\n' md5sum | md5sum" | cut -d' ' -f1)
  [ "$sa" = "$sb" ] || { log "SHIP SAMPLE MD5 MISMATCH"; exit 1; }
  for f in scripts/*.py scripts/*.sh data/train.jsonl data/dev.jsonl; do [ "$(md5sum $f | cut -d' ' -f1)" = "$(gssh "md5sum $RD/$f" | cut -d' ' -f1)" ] || { log "MD5 MISMATCH $f"; exit 1; }; done
  log "ship OK: $(wc -l < state/files.txt) files, size manifest + 1/400 content md5 + scripts/manifests md5 match"; mark ship; fi
if ! done_ env; then ensure_vm; gssh "cd $RD && bash scripts/gpu_env_setup.sh" >> logs/gpu_env.log 2>&1; grep -q GPU_ENV_OK logs/gpu_env.log && mark env || { log "env failed"; exit 1; }; fi
if ! done_ loadcheck; then rjob loadcheck && { gssh "grep -E 'LOADCHECK|BN_ASSERT' $RD/work/loadcheck.log" | tee -a logs/driver.log; mark loadcheck; } || { log "REAL 600M LOAD CHECK FAILED: stopping before any training"; exit 1; }; fi
for C in whisper conformer; do done_ train_$C && continue; stopq; hb
  [ $(cost_inr) -gt $CAP_INR ] && { log "CAP reached INR $(cost_inr)"; touch state/CAP_STOP; exit 0; }
  log "TRAIN $C start (gpu INR $(cost_inr))"; rjob train_$C && mark train_$C || { log "train_$C failed"; exit 1; }
  rjob decode_$C && mark decode_$C || { log "decode_$C failed"; exit 1; }
done
mkdir -p out/ft_tx out/train_logs
for C in whisper conformer; do gsync $GPU_USER@$GPU_HOST:$RD/out/ft_tx/v04_$C/ out/ft_tx/v04_$C/; done
gsync $GPU_USER@$GPU_HOST:$RD/work/whisper/best/ out/v04_whisper_best/; gsync $GPU_USER@$GPU_HOST:$RD/work/whisper/final/ out/v04_whisper_final/; gsync $GPU_USER@$GPU_HOST:$RD/work/conformer/ckpt/best.pt $GPU_USER@$GPU_HOST:$RD/work/conformer/ckpt/final.pt out/
gsync $GPU_USER@$GPU_HOST:$RD/work/whisper/train.log out/train_logs/whisper.log; gsync $GPU_USER@$GPU_HOST:$RD/work/conformer/train.log out/train_logs/conformer.log
n1=$(ls out/ft_tx/v04_whisper | wc -l); n2=$(ls out/ft_tx/v04_conformer | wc -l); log "pulled decodes: v04_whisper $n1 consults, v04_conformer $n2 consults (score: ft_tx/<engine>/<uid>.json, segments start/end/text)"
export GPU_T1=$(date +%s); spend $(cost_inr) gpu_rental_total "$GPU_NAME"; mark gpu_released; stop_vm; log "ALL DONE"
