#!/bin/bash
# Lever A on eta-ft-gpu7 (t4 decode ran on CPU). Waits for env.done of drive_b, then a0 a1 a2 base_a1 sequentially, pulls to out/, scores. Does not manage the VM (drive_b's watchdog/trap do). STOP: state_b/STOP_A
X=$HOME/oc/fable/whisperft-ctx-20261206; W=$HOME/oc/fable/whisperft-20261206; S=$X/state_b; cd $X
RD=oc/fable/whisperft-20261206; . $HOME/oc/fable/gcp_env.sh >/dev/null 2>&1
log(){ echo "$(date +%FT%T) A: $*" | tee -a logs/driver_b.log; }
gssh(){ . $S/gpu.env; ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 $GPU_USER@$GPU_HOST "export PYTHONUTF8=1 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false; cd ~/$RD; $*"; }
gsync(){ . $S/gpu.env; local t; for t in 1 2 3 4 5; do rsync -aL --partial --timeout=300 -e "ssh -i $GPU_KEY -o StrictHostKeyChecking=no" "$@" && return 0; sleep $((t*30)); done; return 1; }
# waits for train.done (was env.done: decodes shared the A100 with Lever B training)
until [ -f $S/train.done ]; do [ -f $S/STOP_A ] && exit 0; [ -f $S/gpu_released.done ] && exit 1; sleep 30; done
echo $$ > $S/driver_a.pid
for j in a0 a1 a2 base_a1; do
  [ -f $S/STOP_A ] && { log STOP; exit 0; }; [ -f $S/A_$j.done ] && continue
  gsync scripts/ $GPU_USER@$GPU_HOST:$RD/ctxb/scripts/ >/dev/null 2>&1; t0=$(date +%s)
  gssh "bash ctxb/scripts/launch_b.sh $j" >> logs/driver_b.log
  while ! r=$(gssh "grep -E 'JOB_OK|JOB_FAIL' work/b_$j.log | tail -1" 2>/dev/null) || [ -z "$r" ]; do [ -f $S/STOP_A ] && exit 0; [ -f $S/gpu_released.done ] && exit 1; sleep 60; done
  log "job $j: $r in $(( $(date +%s)-t0 )) s | $(gssh "tail -qn2 work/b_$j.log | cut -c1-150" 2>/dev/null | tr '\n' ' ')"
  case "$r" in JOB_OK*) ;; *) log "FAILED $j"; exit 1;; esac
  case $j in base_a1) f=base_a1;; *) f=ft_$j;; esac
  gsync $GPU_USER@$GPU_HOST:$RD/ctxb/out/$f.jsonl out/ && touch $S/A_$j.done
done
log "A decodes done; scoring"; $W/venv/bin/python -B scripts/score_ctx.py > logs/score_ctx.log 2>&1 && log "SCORED out/ctx_results.md" || log "score failed"
