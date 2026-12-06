#!/bin/bash
# t4 driver: whisper-large-v3-turbo consult-English fine-tune, end to end. Resumable (state/<step>.done); survives bridge drops (run under setsid nohup).
# Launch: setsid nohup bash scripts/drive.sh >> logs/driver.out 2>&1 < /dev/null &      Stop cleanly: touch state/STOP
W=$HOME/oc/fable/whisperft-20261206; cd $W; mkdir -p state logs out work
export PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/google-cloud-sdk/bin:$HOME/.local/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/eta-gcp/clinical-infra-sa.json GOOGLE_CLOUD_PROJECT=clinical-infra
PY=$W/venv/bin/python; RD=oc/fable/whisperft-20261206; USD_INR=85; GUARD_INR=18000; CAP_INR=20000
log(){ echo "$(date +%FT%T) $*" | tee -a logs/driver.log; }
done_(){ [ -f state/$1.done ]; }; mark(){ touch state/$1.done; log "STEP DONE $1"; }
stopq(){ [ -f state/STOP ] && { log "STOP file present, exiting"; exit 0; }; }
spend(){ python3 -c "import json,time;open(\"spend.jsonl\",\"a\").write(json.dumps({\"t\":time.strftime(\"%FT%T\"),\"inr\":$1,\"what\":\"$2\",\"note\":\"$3\"})+\"\n\")"; }
gssh(){ . state/gpu.env; ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 $GPU_USER@$GPU_HOST "export PYTHONUTF8=1 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PATH=\$HOME/.local/bin:\$PATH; cd ~/$RD 2>/dev/null; $*"; }
gsync(){ . state/gpu.env; rsync -aL --partial --exclude __pycache__ -e "ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30" "$@"; }
gpu_cost_inr(){ . state/gpu.env; T1=${GPU_T1:-$(date +%s)}; python3 -c "print(round(($T1-$GPU_T0-$(cat state/gpu_stopped_s 2>/dev/null || echo 0))/3600*$GPU_RATE_USD_H*$USD_INR))"; }
hb(){ date +%s > state/driver.hb; }
log "driver start pid $$"; echo $$ > state/driver.pid
# ---------- 0. Neon (Gemini) labels for the English consults that lacked them
if ! done_ labels; then
  T_END=$(( $(date +%s) + 4*3600 ))
  until grep -q "SET DONE en1" labelfix/runset_en1.log 2>/dev/null || [ $(date +%s) -gt $T_END ]; do stopq; sleep 120; done
  if grep -q "SET DONE en1" labelfix/runset_en1.log; then (cd labelfix && python3 -B pipeline.py label en1 >> ../logs/label_en1.log 2>&1); log "en1 labels: $(tail -3 logs/label_en1.log | tr "\n" " " | cut -c1-300)"
  else log "en1 labelling not finished in 4 h: continuing with the labels that exist"; fi
  I=$(python3 -c "import json;print(round(sum(json.loads(l).get(\"inr\",0) for l in open(\"labelfix/spend.jsonl\"))))" 2>/dev/null || echo 0); spend ${I:-0} neon_labels_en1 "Gemini batch labelling of English consults (wait-fixed labeller copy)"; mark labels; fi
# ---------- 1. CPU-side data
if ! done_ data; then $PY -B scripts/build_data.py > logs/build_data_final.log 2>&1 && grep -q BUILD_DATA_DONE logs/build_data_final.log && mark data || { log "build_data failed"; exit 1; }; fi
if ! done_ cut; then
  until grep -q CUT_DONE logs/cut_audio.log 2>/dev/null && grep -q CUT_DONE logs/cut_audio_rev.log 2>/dev/null; do stopq; sleep 60; done
  $PY -B scripts/cut_audio.py data/audio 4 data/cand_train.jsonl data/cand_dev.jsonl > logs/cut_audio2.log 2>&1; grep -q CUT_DONE logs/cut_audio2.log && mark cut || { log "cut failed"; exit 1; }; fi
if ! done_ cut_ho; then until grep -q CUT_DONE logs/cut_audio_ho.log 2>/dev/null; do stopq; sleep 60; done; mark cut_ho; fi
if ! done_ ls; then until grep -q LS_DONE logs/prep_ls.log 2>/dev/null; do stopq; sleep 60; done; mark ls; fi
$PY -B - <<PYX
import json,os
n=sum(1 for f in ("data/cand_train.jsonl","data/cand_dev.jsonl") for l in open(f)); have=sum(1 for f in ("data/cand_train.jsonl","data/cand_dev.jsonl") for l in open(f) if os.path.exists("data/audio/%s/%s.wav"%(json.loads(l)["uid"],json.loads(l)["id"])))
print("AUDIO_CHECK windows",n,"with wav",have)
PYX
# ---------- 2. GPU
until done_ gpu; do stopq
  bash scripts/provision_gpu.sh >> logs/provision.log 2>&1; rc=$?
  if [ $rc -eq 0 ]; then mark gpu; else log "GPU PROVISIONING BLOCKED (rc $rc); retry in 10 min. See logs/provision.log"; touch state/NEEDS_GPU; sleep 600; fi
done; rm -f state/NEEDS_GPU
. state/gpu.env; log "GPU node $GPU_NAME $GPU_TYPE $GPU_ZONE $GPU_HOST rate USD $GPU_RATE_USD_H/h (list-price estimate, UNVERIFIED)"
spend 0 gpu_rental_start "$GPU_NAME $GPU_ZONE rate USD $GPU_RATE_USD_H/h UNVERIFIED list price"
stop_vm(){ . state/gpu.env; log "stopping $GPU_NAME (trap/exit)"; date +%s > state/gpu_stop_ts; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1; }
# ensure the VM is RUNNING and ssh-reachable (a relaunch after a trap/watchdog stop restarts it); refreshes GPU_HOST (ephemeral ip) and resyncs scripts.
ensure_vm_up(){ . state/gpu.env; st=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format="get(status)" 2>/dev/null)
  if [ "$st" != "RUNNING" ]; then log "ensure_vm_up: $GPU_NAME is $st: starting"
    for t in 1 2 3 4 5; do gcloud compute instances start $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1 && break; sleep 30; done
    if [ -f state/gpu_stop_ts ]; then echo $(( $(cat state/gpu_stopped_s 2>/dev/null || echo 0) + $(date +%s) - $(cat state/gpu_stop_ts) )) > state/gpu_stopped_s; rm -f state/gpu_stop_ts; fi
    IP=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format="get(networkInterfaces[0].accessConfigs[0].natIP)")
    [ -n "$IP" ] && sed -i "s/^GPU_HOST=.*/GPU_HOST=$IP/" state/gpu.env; rm -f state/WATCHDOG_STOPPED; fi
  . state/gpu.env; ok=0; for i in $(seq 1 60); do gssh "echo up" >/dev/null 2>&1 && { ok=1; break; }; sleep 15; done
  [ $ok = 1 ] || { log "ensure_vm_up: ssh to $GPU_HOST failed"; exit 4; }
  gsync scripts/ $GPU_USER@$GPU_HOST:$RD/scripts/ >/dev/null 2>&1; hb; }
trap "rc=\$?; if [ -f state/gpu.env ] && ! done_ gpu_released; then log \"driver exit rc=\$rc before GPU release\"; stop_vm; fi" EXIT
. state/gpu.env
op=$(cat state/watchdog.pid 2>/dev/null); [ -n "$op" ] && grep -q gpu_watchdog /proc/$op/cmdline 2>/dev/null && { log "killing old watchdog $op"; kill $op; }
(setsid nohup bash scripts/gpu_watchdog.sh 1800 >> logs/watchdog.log 2>&1 < /dev/null &)
ensure_vm_up; log "watchdog pid $(cat state/watchdog.pid 2>/dev/null)"; gssh "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" | tee -a logs/driver.log
# ---------- 3. ship, env
if ! done_ ship; then ensure_vm_up
  gssh "mkdir -p $RD/scripts $RD/data $RD/logs $RD/work $RD/out_ho $RD/out_ggml $RD/ext/whisper.cpp/models $RD/ext/whisper_openai/whisper/assets" && \
  gsync scripts/ $GPU_USER@$GPU_HOST:$RD/scripts/ && gsync ext/whisper.cpp/models/convert-h5-to-ggml.py $GPU_USER@$GPU_HOST:$RD/ext/whisper.cpp/models/ && \
  gsync ext/whisper_openai/whisper/assets/mel_filters.npz $GPU_USER@$GPU_HOST:$RD/ext/whisper_openai/whisper/assets/ && \
  gsync data/cand_train.jsonl data/cand_dev.jsonl data/heldout_eval.jsonl data/heldout_uids.txt data/heldout_patients.txt data/ls_clean $GPU_USER@$GPU_HOST:$RD/data/ && \
  gsync data/audio_ho $GPU_USER@$GPU_HOST:$RD/data/ && gsync data/audio $GPU_USER@$GPU_HOST:$RD/data/ && \
  for f in scripts/*.py; do a=$(md5sum $f | cut -d" " -f1); b=$(gssh "md5sum $f" | cut -d" " -f1); [ "$a" = "$b" ] || { log "MD5 MISMATCH $f"; exit 1; }; done && \
  log "remote wav count: $(gssh "find data/audio -name \"*.wav\" | wc -l") local: $(find data/audio -name "*.wav" | wc -l)" && mark ship || { log "ship failed"; exit 1; }; fi
if ! done_ env; then ensure_vm_up; gssh "bash scripts/gpu_env_setup.sh" >> logs/gpu_env.log 2>&1; grep -q GPU_ENV_OK logs/gpu_env.log && { grep GPU_ENV_OK logs/gpu_env.log | tail -1 | tee -a logs/driver.log; mark env; } || { log "env failed"; exit 1; }; fi
# ---------- remote job helper: launch in background on the VM, poll for JOB_OK / JOB_FAIL
rjob(){ n=$1; ensure_vm_up; . state/gpu.env; [ -z "$EXTRA" ] && [ "$GPU_TYPE" = g2-standard-16 ] && EXTRA="BS=4 ACC=8 DBS=24"; gssh "$EXTRA bash scripts/launch_job.sh $n" >> logs/driver.log
  while true; do stopq; hb; r=$(gssh "grep -E \"JOB_OK|JOB_FAIL\" work/$n.log | tail -1" 2>/dev/null)
    [ -n "$r" ] && break
    st=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format="get(status)" 2>/dev/null)
    if [ -n "$st" ] && [ "$st" != RUNNING ]; then log "VM $st during $n: restarting and relaunching job"; ensure_vm_up; gssh "$EXTRA bash scripts/launch_job.sh $n" >> logs/driver.log; continue; fi
    c=$(( $(gpu_cost_inr) )); [ "$c" -gt $CAP_INR ] && { log "HARD CAP INR $c > $CAP_INR: exiting (trap stops the VM)"; exit 3; }
    [ "$c" -gt $GUARD_INR ] && { log "GPU SPEND INR $c > $GUARD_INR guard: asking trainer to stop"; gssh "mkdir -p work/run; touch work/run/STOP"; }
    log "poll $n: $(gssh "tail -qn1 work/$n.log | cut -c1-200" 2>/dev/null) (gpu INR $c)"; hb; sleep ${POLL:-240}; done
  log "remote job $n: $r"; case "$r" in JOB_OK*) return 0;; *) return 1;; esac; }
# ---------- 4. base decode (agreement filter) -> final data
if ! done_ decode_base; then POLL=240 rjob decode_base && mark decode_base || { log "decode_base failed"; exit 1; }; fi
if ! done_ make_final; then rjob make_final && gssh "cat data/final_report.json" > data/final_report.json && gsync $GPU_USER@$GPU_HOST:$RD/data/train_final.jsonl $GPU_USER@$GPU_HOST:$RD/data/dev_final.jsonl data/ && log "FINAL DATA: $(python3 -c "import json;d=json.load(open(\"data/final_report.json\"));print({k:(v[\"hours_kept\"],v[\"windows_kept\"],v[\"consults\"]) for k,v in d.items()})")" && mark make_final || { log "make_final failed"; exit 1; }; fi
# ---------- 5. GPU smoke then training
if ! done_ smoke_gpu; then rjob smoke && gssh "grep SMOKE_OK work/smoke_gpu/train.log" | tee -a logs/driver.log && mark smoke_gpu || { log "GPU smoke failed"; exit 1; }; fi
if ! done_ train; then
  POLL=240 rjob train && mark train || { if gssh "grep -c \"out of memory\" work/train.log" 2>/dev/null | grep -qv "^0"; then log "OOM: retry with bs 8 accum 4"; gssh "rm -rf work/run; mv work/train.log work/train.log.oom; rm -f work/train.pid"; EXTRA="$(if [ "$GPU_TYPE" = g2-standard-16 ]; then echo BS=2 ACC=16 DBS=16; else echo BS=8 ACC=4; fi)" POLL=240 rjob train && mark train; fi; }
  done_ train || { log "training failed"; exit 1; }
  gssh "cat work/run/TRAIN_SUMMARY.json" | tee -a logs/driver.log | head -40; fi
# ---------- 6. held-out decode + ggml conversion
if ! done_ heldout; then POLL=180 rjob heldout && mark heldout || { log "heldout decode failed"; exit 1; }; fi
if ! done_ convert; then rjob convert && mark convert || { log "convert failed"; exit 1; }; fi
# ---------- 7. pull results, release the GPU
if ! done_ pull; then ensure_vm_up; mkdir -p out/ho out/ggml out/hf_best_fp16 out/run out/ckpt
  gsync $GPU_USER@$GPU_HOST:$RD/out_ho/ out/ho/ && gsync $GPU_USER@$GPU_HOST:$RD/out_ggml/ggml-model.bin out/ggml/ && gsync $GPU_USER@$GPU_HOST:$RD/work/best_fp16/ out/hf_best_fp16/ && \
  gsync $GPU_USER@$GPU_HOST:$RD/work/run/evals.jsonl $GPU_USER@$GPU_HOST:$RD/work/run/train.log $GPU_USER@$GPU_HOST:$RD/work/run/best.json $GPU_USER@$GPU_HOST:$RD/work/run/TRAIN_SUMMARY.json out/run/ && \
  gsync $GPU_USER@$GPU_HOST:$RD/work/run/best.pt $GPU_USER@$GPU_HOST:$RD/work/run/final.pt out/ckpt/ && gsync $GPU_USER@$GPU_HOST:$RD/logs/env_gpu_freeze.txt out/run/ && mark pull || { log "pull failed"; exit 1; }; fi
if ! done_ gpu_released; then export GPU_T1=$(date +%s); C=$(gpu_cost_inr); gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1
  gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format="get(status)" >> logs/provision.log 2>&1; spend $C gpu_rental_total "$GPU_NAME stopped (never deleted); estimate from list price"; log "GPU released (stopped); rental estimate INR $C"; mark gpu_released; fi
# ---------- 8. t4: score, ggml check, package, upload
if ! done_ score; then $PY -B scripts/score_heldout.py base=out/ho/base.jsonl ft_best=out/ho/best.jsonl ft_final=out/ho/final.jsonl > logs/score_heldout.log 2>&1; grep -q SCORE_DONE logs/score_heldout.log && mark score || { log "score failed"; exit 1; }; fi
if ! done_ ggml_check; then bash scripts/ggml_check.sh >> logs/ggml_check.log 2>&1; mark ggml_check; fi
if ! done_ upload; then $PY -B scripts/finalize.py >> logs/finalize.log 2>&1 && bash scripts/upload_model.sh >> logs/upload.log 2>&1 && grep -q UPLOAD_DONE logs/upload.log && mark upload || { log "upload failed"; exit 1; }; fi
log "ALL DONE. outputs in $W/out ; model at gs://clinical-infra-eta-models/whisper-large-v3-turbo-consult-en-v01/"
