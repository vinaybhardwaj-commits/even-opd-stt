#!/bin/bash
# t4 driver for lever A (context biasing). Resumable via state/*.done; trap stops the VM on exit; STOP file = clean exit. Launch: setsid nohup nice -n 10 bash scripts/drive_ctx.sh >> logs/driver.out 2>&1 < /dev/null &
X=$HOME/oc/fable/whisperft-ctx-20261206; W=$HOME/oc/fable/whisperft-20261206; cd $X
export PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/google-cloud-sdk/bin:$HOME/.local/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/eta-gcp/clinical-infra-sa.json GOOGLE_CLOUD_PROJECT=clinical-infra
. $HOME/oc/fable/gcp_env.sh 2>/dev/null
PY=$W/venv/bin/python; RD=oc/fable/whisperft-20261206; USD_INR=85; CAP_INR=8000
log(){ echo "$(date +%FT%T) $*" | tee -a logs/driver.log; }
done_(){ [ -f state/$1.done ]; }; mark(){ touch state/$1.done; log "STEP DONE $1"; }
stopq(){ [ -f state/STOP ] && { log "STOP present, exiting"; exit 0; }; }
echo $$ > state/driver.pid; date +%s > state/driver.hb
. $W/state/gpu.env
gssh(){ ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 $GPU_USER@$GPU_HOST "export PYTHONUTF8=1 LC_ALL=C.UTF-8 PATH=\$HOME/.local/bin:\$PATH; cd ~/$RD; $*"; }
gsync(){ rsync -aL --partial --exclude __pycache__ -e "ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30" "$@"; }
T0=$(date +%s)
cost(){ python3 -c "print(round(($(date +%s)-$T0)/3600*$GPU_RATE_USD_H*$USD_INR))"; }
stop_vm(){ log "stopping $GPU_NAME"; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/gcloud.log 2>&1; }
trap "rc=\$?; log \"driver exit rc=\$rc\"; stop_vm; rm -f state/driver.pid" EXIT
# watchdog: stops the VM if the driver heartbeat is older than 30 min
( setsid nohup bash -c "while kill -0 $$ 2>/dev/null; do sleep 120; [ \$(( \$(date +%s) - \$(cat $X/state/driver.hb) )) -gt 1800 ] && { gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra; exit; }; done" >> logs/watchdog.log 2>&1 < /dev/null & )
st=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format="get(status)")
if [ "$st" != RUNNING ]; then log "starting $GPU_NAME ($st)"; gcloud compute instances start $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/gcloud.log 2>&1 || { log "VM START FAILED"; exit 4; }; fi
IP=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format="get(networkInterfaces[0].accessConfigs[0].natIP)"); GPU_HOST=$IP
ok=0; for i in $(seq 1 60); do gssh "echo up" >/dev/null 2>&1 && { ok=1; break; }; sleep 15; done; [ $ok = 1 ] || { log "ssh failed"; exit 4; }
log "VM up at $GPU_HOST"
gssh "mkdir -p ctx/out ctx/work"; gsync scripts/ $GPU_USER@$GPU_HOST:$RD/ctx/scripts/ && gsync out/prompts.json $GPU_USER@$GPU_HOST:$RD/ctx/ && gsync scripts/decode_prompt.py scripts/ctx_jobs.sh $GPU_USER@$GPU_HOST:$RD/scripts/ || { log "ship failed"; exit 1; }
rjob(){ n=$1; gssh "bash scripts/ctx_jobs.sh $n > ctx/work/$n.log 2>&1 < /dev/null" ; r=$(gssh "grep -E 'JOB_OK|JOB_FAIL' ctx/work/$n.log | tail -1"); log "job $n: $r | $(gssh "tail -n2 ctx/work/$n.log | cut -c1-200" | tr '\n' ' ')"; date +%s > state/driver.hb
  c=$(cost); [ "$c" -gt $CAP_INR ] && { log "CAP INR $c"; exit 3; }; case "$r" in JOB_OK*) return 0;; *) return 1;; esac; }
for j in smoke a0 a1 a2 base_a1; do stopq; if ! done_ $j; then
  # long jobs run detached on the VM so a bridge drop does not kill them; poll
  gssh "[ -f ctx/work/$j.log ] && grep -qE 'JOB_OK|JOB_FAIL' ctx/work/$j.log || (setsid nohup bash scripts/ctx_jobs.sh $j > ctx/work/$j.log 2>&1 < /dev/null &)"
  while true; do stopq; date +%s > state/driver.hb; r=$(gssh "grep -E 'JOB_OK|JOB_FAIL' ctx/work/$j.log | tail -1"); [ -n "$r" ] && break; log "poll $j: $(gssh "tail -n1 ctx/work/$j.log | cut -c1-160") (INR $(cost))"; c=$(cost); [ "$c" -gt $CAP_INR ] && { log "CAP"; exit 3; }; sleep 60; done
  log "job $j: $r"; case "$r" in JOB_OK*) mark $j;; *) log "job $j FAILED"; exit 1;; esac
  [ $j = smoke ] && gssh "grep -E 'SMOKE' ctx/work/smoke.log | cut -c1-300" | tee -a logs/driver.log
fi; done
gsync $GPU_USER@$GPU_HOST:$RD/ctx/out/ out/ || { log "pull failed"; exit 1; }
mark pulled; stop_vm; trap - EXIT; rm -f state/driver.pid
log "GPU released; est INR $(cost)"
if [ -f scripts/score_ctx.py ]; then $PY -B scripts/score_ctx.py > logs/score_ctx.log 2>&1 && mark scored; fi
log "LEVER A DONE"
