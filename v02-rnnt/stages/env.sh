# sourced by the driver and every stage. Never uses evenprod: service account auth (config etasa) only.
W=$HOME/oc/fable/sttft-v3-20261205; cd $W; mkdir -p state logs out work
export PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/google-cloud-sdk/bin:$HOME/.local/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa GOOGLE_APPLICATION_CREDENTIALS=$HOME/.config/eta-gcp/clinical-infra-sa.json GOOGLE_CLOUD_PROJECT=clinical-infra
PY=$W/venv/bin/python; LLMPY=$HOME/oc/llm-pool/.venv/bin/python; MODEL_BUCKET=gs://clinical-infra-eta-models/indicconformer600m-consult-ft-v02
CAP_INR=100000; USD_INR=85
log(){ echo "$(date +%FT%T) $*" | tee -a $W/train_drive.log; }   # launch the driver with its stdout to logs/driver.out (not train_drive.log) so lines are not doubled
done_(){ [ -f $W/state/$1.done ]; }; mark(){ touch $W/state/$1.done; log "STEP DONE $1"; }
stopq(){ [ -f $W/state/STOP ] && { log "STOP file present, exiting"; exit 0; }; return 0; }
spend(){ python3 -c "import json,time,sys;open('$W/spend.jsonl','a').write(json.dumps({'t':time.strftime('%FT%T'),'inr':float(sys.argv[1]),'what':sys.argv[2],'note':sys.argv[3] if len(sys.argv)>3 else ''})+'\n')" "$@"; }
gssh(){ . $W/state/gpu.env; ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 $GPU_USER@$GPU_HOST "export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1; $*"; }
gsync(){ . $W/state/gpu.env; rsync -aL --partial -e "ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30" "$@"; }   # -L: never ship dangling symlinks (FIXES-1335 item 1)
gpu_cost_inr(){ . $W/state/gpu.env; T1=${GPU_T1:-$(date +%s)}; python3 -c "print(round(($T1-$GPU_T0)/3600*$GPU_RATE_USD_H*$USD_INR))"; }
# --- v0.2 refuter fixes (V3/V6) ---
stopq75(){ [ -f $W/state/STOP ] && { log "STOP file present, stage exiting rc=75 (never marked done)"; exit 75; }; return 0; }   # inside a stage: rc 75 = gate stop, so the .done marker is never written
wd_alive(){ local p; p=$(cat $W/state/watchdog.pid 2>/dev/null); [ -n "$p" ] && grep -aq gpu_watchdog /proc/$p/cmdline 2>/dev/null; }
stop_wd(){ local p; p=$(cat $W/state/watchdog.pid 2>/dev/null); [ -n "$p" ] && grep -aq gpu_watchdog /proc/$p/cmdline 2>/dev/null && kill $p 2>/dev/null; rm -f $W/state/watchdog.pid; }
start_wd(){ stop_wd; (setsid nohup bash $W/scripts/gpu_watchdog.sh 2700 >> $W/logs/watchdog.log 2>&1 < /dev/null 9>&- &); sleep 2; wd_alive && log "watchdog started pid $(cat $W/state/watchdog.pid) (idle limit 45 min)" || log "WARNING watchdog did not start"; }
ensure_vm(){   # start of s14..s20: a relaunch stops the VM (driver EXIT trap); bring it back, refresh the IP, make sure exactly one live watchdog exists
  . $W/state/gpu.env; local ST NIP i
  ST=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format='get(status)' 2>>$W/logs/provision.log)
  if [ "$ST" != RUNNING ]; then
    log "ensure_vm: $GPU_NAME is '$ST', starting it"
    for i in $(seq 1 45); do gcloud compute instances start $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> $W/logs/provision.log 2>&1 && break; log "ensure_vm start try $i failed"; sleep 60; done
    NIP=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format='get(networkInterfaces[0].accessConfigs[0].natIP)'); [ -n "$NIP" ] || { log "ensure_vm: no IP"; exit 1; }
    sed -i "s/^GPU_HOST=.*/GPU_HOST=$NIP/" $W/state/gpu.env; . $W/state/gpu.env
    for i in $(seq 1 40); do gssh "echo up" >/dev/null 2>&1 && break; sleep 15; done
  fi
  gssh "echo vm-ok" >/dev/null 2>&1 || { log "ensure_vm: ssh to $GPU_HOST failed"; exit 1; }
  wd_alive || start_wd
}
