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
