. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
while [ -f $W/state/HOLD_s16 ]; do stopq75; log "s16 held (state/HOLD_s16 present)"; sleep 60; done
ensure_vm; . state/gpu.env; R=oc/fable/sttft-v3-20261205
# stage A: CTC LR sweep (1e-4, 3e-4) from the BASE model, 3 epochs, eval every 10% of the steps (sweep_v3.sh on the node, flock-guarded, resumable)
gssh "cd ~/$R && (test -f work/SWEEP_DONE || (setsid nohup flock -n work/sweep.lock bash scripts/sweep_v3.sh > work/sweep.out 2>&1 < /dev/null &)); sleep 2; echo launched"
log "stage A training launched; polling"
while true; do stopq75
  gssh "test -f ~/$R/work/SWEEP_DONE" 2>/dev/null && break
  c=$(gpu_cost_inr); if [ "$c" -gt 30000 ]; then log "GPU spend INR $c > 30000 guard: asking trainer to stop"; gssh "touch ~/$R/work/STOP"; fi
  gssh "tail -qn1 \$(ls -t ~/$R/work/lr*/train.log | head -1)" 2>/dev/null | sed "s/^/trainlog: /" | tail -1 | tee -a $W/train_drive.log
  sleep 600
done
gssh "cd ~/$R/work && tar cf - sweep_result.json lr*/evals.jsonl lr*/train.log lr*/dev_base.json lr*/best_ok.json 2>/dev/null" | tar xf - -C out/ || true
gssh "test -s ~/$R/work/winner.pt" || { log "no winner.pt"; exit 1; }
cat out/sweep_result.json | head -c 1500 | tee -a $W/train_drive.log
