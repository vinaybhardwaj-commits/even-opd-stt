#!/bin/bash
# MedGemma 2 (largest: 26B-A4B-it, bf16) serving driver. Resumable; run: setsid nohup bash drive.sh >> logs/driver.out 2>&1 < /dev/null &
W=$HOME/oc/fable/medgemma2-20261206; cd $W; mkdir -p state logs
. $HOME/oc/fable/gcp_env.sh
PROJ=clinical-infra; N=eta-medgemma-1; KEY=$HOME/.ssh/eta_ft_gpu; MODEL=google/medgemma-2-26B-A4B-it; REV=7b3cfd24a9016d61812993108993b225c840f38e
SO="-i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 -o ConnectTimeout=20 -o LogLevel=ERROR"
log(){ echo "$(date +%FT%T) $*" | tee -a logs/driver.log; }
echo $$ > state/driver.pid
rate_of(){ case $1 in a3-highgpu-1g) echo 11.0;; a2-ultragpu-1g) echo 5.1;; g2-standard-48) echo 4.0;; a2-highgpu-2g) echo 7.4;; esac; }
tp_of(){ case $1 in g2-standard-48) echo 4;; a2-highgpu-2g) echo 2;; *) echo 1;; esac; }
ip_of(){ gcloud compute instances describe $N --zone=$1 --project=$PROJ --format="get(networkInterfaces[0].accessConfigs[0].natIP)"; }
gssh(){ . state/gpu.env; ssh $SO eta@$GPU_HOST "$@"; }
# ---- 1. VM
find_existing(){ gcloud compute instances list --project=$PROJ --filter="name=$N" --format="value(zone.basename(),machineType.basename(),status)" 2>/dev/null | head -1; }
if [ ! -f state/gpu.env ]; then
  E=$(find_existing)
  if [ -n "$E" ]; then set -- $E; Z=$1; MT=$2
  else
    ZONES="asia-south1-a asia-south1-b asia-south1-c asia-southeast1-a asia-southeast1-b asia-southeast1-c asia-northeast1-a asia-northeast1-b asia-northeast1-c asia-northeast3-a asia-northeast3-b asia-northeast3-c asia-east1-a asia-east1-b asia-east1-c us-central1-a us-central1-b us-central1-c us-central1-f europe-west4-a europe-west4-b europe-west4-c"
    Z=""; while [ -z "$Z" ]; do
      [ -f state/STOP ] && { log STOP; exit 0; }
      for MT in a3-highgpu-1g a2-ultragpu-1g g2-standard-48 a2-highgpu-2g; do for ZZ in $ZONES; do
        for DT in pd-ssd pd-balanced; do
          if gcloud compute instances create $N --project=$PROJ --zone=$ZZ --machine-type=$MT --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
             --boot-disk-size=300GB --boot-disk-type=$DT --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --labels=purpose=eta-medgemma2 2>state/create.err; then Z=$ZZ; break 3; fi
          grep -qiE 'disk type|pd-ssd' state/create.err || break
        done
        log "no $MT in $ZZ: $(grep -m1 -oE 'ZONE_RESOURCE_POOL_EXHAUSTED|QUOTA_EXCEEDED|Quota[^.]*|was not found|does not exist[^.]*|not (supported|available)[^.]*' state/create.err | head -1 | cut -c1-110)"
      done; done
      [ -z "$Z" ] && { log "all types/zones exhausted; retry in 10 min"; sleep 600; }
    done
  fi
  printf "GPU_HOST=%s\nGPU_ZONE=%s\nGPU_TYPE=%s\nGPU_RATE_USD_H=%s\nGPU_TP=%s\nGPU_T0=%s\n" "$(ip_of $Z)" "$Z" "$MT" "$(rate_of $MT)" "$(tp_of $MT)" "$(date +%s)" > state/gpu.env
  log "VM CREATED $N $MT $Z rate USD $(rate_of $MT)/h (list-price estimate UNVERIFIED)"
  python3 -c "import json,time;open('spend.jsonl','a').write(json.dumps({'t':time.strftime('%FT%T'),'what':'vm_start','vm':'$N','type':'$MT','zone':'$Z','usd_per_h':$(rate_of $MT),'note':'list price UNVERIFIED'})+'\n')"
fi
. state/gpu.env
st=$(gcloud compute instances describe $N --zone=$GPU_ZONE --project=$PROJ --format="get(status)")
if [ "$st" != RUNNING ]; then log "starting $N ($st)"; gcloud compute instances start $N --zone=$GPU_ZONE --project=$PROJ >> logs/driver.log 2>&1; sed -i "s/^GPU_HOST=.*/GPU_HOST=$(ip_of $GPU_ZONE)/" state/gpu.env; rm -f state/WATCHDOG_STOPPED; fi
. state/gpu.env
ok=0; for i in $(seq 1 80); do gssh "echo up" >/dev/null 2>&1 && { ok=1; break; }; sleep 15; done; [ $ok = 1 ] || { log "ssh to VM failed"; exit 4; }
log "VM ssh up $GPU_HOST"
for i in $(seq 1 60); do gssh "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" > state/gpus.txt 2>/dev/null && [ -s state/gpus.txt ] && break; sleep 20; done
log "GPUs: $(tr '\n' ';' < state/gpus.txt)"
# ---- 2. install, download, serve
if [ ! -f state/setup.done ]; then
  . state/gpu.env
  ssh $SO eta@$GPU_HOST "mkdir -p ~/.cache/huggingface ~/models" && scp $SO $HOME/.cache/huggingface/token eta@$GPU_HOST:.cache/huggingface/token >/dev/null 2>&1 && ssh $SO eta@$GPU_HOST "chmod 600 ~/.cache/huggingface/token"
  gssh "bash -s" > logs/setup.log 2>&1 <<REMOTE
set -e
sudo systemctl stop unattended-upgrades 2>/dev/null || true
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-dev build-essential ninja-build
python3 -m venv ~/venv || (sudo apt-get update && sudo apt-get install -y python3-venv && python3 -m venv ~/venv)
~/venv/bin/pip install -q --upgrade pip
~/venv/bin/pip install -q vllm==0.31.0 "huggingface_hub[hf_transfer]"
HF_HUB_ENABLE_HF_TRANSFER=1 ~/venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', local_dir='/home/eta/models/mg2'))"
sudo tee /etc/systemd/system/vllm.service >/dev/null <<UNIT
[Unit]
Description=vLLM MedGemma2
After=network-online.target
[Service]
Environment=PATH=/home/eta/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
User=eta
Environment=HF_HUB_OFFLINE=1
ExecStart=/home/eta/venv/bin/vllm serve /home/eta/models/mg2 --served-model-name medgemma2 --dtype bfloat16 --max-model-len 16384 --tensor-parallel-size $GPU_TP --gpu-memory-utilization 0.90 --host 127.0.0.1 --port 8000
Restart=always
RestartSec=20
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload; sudo systemctl enable --now vllm
echo SETUP_OK
REMOTE
  grep -q SETUP_OK logs/setup.log && touch state/setup.done || { log "setup failed, see logs/setup.log"; exit 5; }
  log "setup done"
fi
# ---- 3. tunnel (resumable, pidfile)
cat > tunnel.sh <<'TUN'
#!/bin/bash
W=$HOME/oc/fable/medgemma2-20261206; cd $W; echo $$ > state/tunnel.pid
while [ ! -f state/STOP_TUNNEL ]; do . state/gpu.env
  ssh -N -L 127.0.0.1:18300:127.0.0.1:8000 -i $HOME/.ssh/eta_ft_gpu -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o LogLevel=ERROR eta@$GPU_HOST
  sleep 10; done
TUN
cat > watchdog.sh <<'WD'
#!/bin/bash
# stops (never deletes) the VM when vLLM has served no request for 6 h
W=$HOME/oc/fable/medgemma2-20261206; cd $W; . $HOME/oc/fable/gcp_env.sh; echo $$ > state/watchdog.pid
SO="-i $HOME/.ssh/eta_ft_gpu -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o LogLevel=ERROR"
last=$(date +%s); prev=-1
while [ ! -f state/STOP_WATCHDOG ]; do . state/gpu.env
  c=$(ssh $SO eta@$GPU_HOST "journalctl -u vllm --no-pager 2>/dev/null | grep -c 'POST /v1'" 2>/dev/null)
  if [ -n "$c" ]; then [ "$c" != "$prev" ] && { last=$(date +%s); prev=$c; }; fi
  if [ $(( $(date +%s) - last )) -gt 21600 ]; then
    echo "$(date +%FT%T) idle 6h: stopping VM" >> logs/watchdog.log; touch state/WATCHDOG_STOPPED
    gcloud compute instances stop eta-medgemma-1 --zone=$GPU_ZONE --project=clinical-infra >> logs/watchdog.log 2>&1
    python3 -c "import json,time;open('spend.jsonl','a').write(json.dumps({'t':time.strftime('%FT%T'),'what':'vm_stop_idle','vm':'eta-medgemma-1','usd_per_h':$GPU_RATE_USD_H})+'\n')"; exit 0; fi
  sleep 600; done
WD
if ! { [ -f state/tunnel.pid ] && kill -0 $(cat state/tunnel.pid) 2>/dev/null; }; then (setsid nohup bash tunnel.sh >> logs/tunnel.log 2>&1 < /dev/null &); fi
if ! { [ -f state/watchdog.pid ] && kill -0 $(cat state/watchdog.pid) 2>/dev/null; }; then (setsid nohup bash watchdog.sh >> logs/watchdog.log 2>&1 < /dev/null &); fi
# ---- 4. wait for serving, smoke test
for i in $(seq 1 180); do curl -sf -m 5 http://127.0.0.1:18300/v1/models >/dev/null 2>&1 && break; sleep 20; done
curl -sf -m 5 http://127.0.0.1:18300/v1/models >/dev/null 2>&1 || { log "endpoint not serving after 60 min; see journalctl -u vllm on VM"; exit 6; }
log "ENDPOINT SERVING http://127.0.0.1:18300/v1 (model medgemma2)"
python3 - <<'PY' | tee -a logs/smoke.log
import json,time,urllib.request
q="Is Pan-D a brand of pantoprazole plus domperidone?"
def call():
    r=urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",json.dumps({"model":"medgemma2","messages":[{"role":"user","content":q}],"max_tokens":50,"temperature":0}).encode(),{"Content-Type":"application/json"})
    t=time.time(); d=json.load(urllib.request.urlopen(r,timeout=300)); return time.time()-t,d
call(); dt,d=call()
print("SMOKE latency_s",round(dt,2),"tokens",d["usage"]["completion_tokens"],"answer:",d["choices"][0]["message"]["content"][:200].replace("\n"," "))
PY
. state/gpu.env
cat > README.md <<RD
# MedGemma 2 judge endpoint
- Endpoint (t4 only): http://127.0.0.1:18300/v1 (OpenAI-compatible; model name medgemma2; no auth)
- Model: $MODEL revision $REV, bf16 (largest MedGemma 2: 26B-A4B MoE; no larger MedGemma 2 exists), vLLM 0.31.0, max-model-len 16384, tp $GPU_TP
- VM: $N, zone $GPU_ZONE, type $GPU_TYPE ($(tr '\n' ' ' < state/gpus.txt)), 300 GB disk, project $PROJ. vLLM is bound to 127.0.0.1:8000 on the VM (no firewall rule); systemd unit vllm.service restarts it.
- Rate: USD $GPU_RATE_USD_H per hour (list-price estimate, UNVERIFIED). Spend log: spend.jsonl
- Tunnel: tunnel.sh (pid state/tunnel.pid), ssh -L 18300 -> VM:8000, restarts itself. Restart: setsid nohup bash tunnel.sh &
- Watchdog: watchdog.sh stops the VM after 6 h without a POST /v1 request in the vLLM journal.
- STOP the VM (never delete): . ~/oc/fable/gcp_env.sh; gcloud compute instances stop $N --zone=$GPU_ZONE --project=$PROJ ; touch state/STOP_WATCHDOG state/STOP_TUNNEL
- RESUME after a stop: rm -f state/STOP_*; setsid nohup bash drive.sh >> logs/driver.out 2>&1 < /dev/null &  (starts the VM, refreshes the IP, restarts tunnel and watchdog)
- Smoke test: $(tail -1 logs/smoke.log)
RD
log "README written; driver done"
