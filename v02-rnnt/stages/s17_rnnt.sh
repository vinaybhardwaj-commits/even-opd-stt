. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
while [ -f $W/state/HOLD_s17 ]; do stopq75; log "s17 held (state/HOLD_s17 present)"; sleep 60; done
ensure_vm; . state/gpu.env; R=oc/fable/sttft-v3-20261205
# stage B: RNNT heads on the frozen stage-A winner (sweep_rnnt.sh)
gssh "cd ~/$R && (test -f work/RNNT_DONE || (setsid nohup flock -n work/rnnt.lock bash scripts/sweep_rnnt.sh > work/rnnt.out 2>&1 < /dev/null &)); sleep 2; echo launched"
log "stage B (RNNT heads) launched; polling"
while true; do stopq75
  gssh "test -f ~/$R/work/RNNT_DONE" 2>/dev/null && break
  c=$(gpu_cost_inr); if [ "$c" -gt 30000 ]; then log "GPU spend INR $c > 30000 guard"; gssh "touch ~/$R/work/STOP"; fi
  gssh "tail -qn1 ~/$R/work/rnnt/train.log" 2>/dev/null | sed "s/^/rnntlog: /" | tee -a $W/train_drive.log
  sleep 300
done
gssh "test -f ~/$R/work/rnnt/TRAIN_DONE && test -s ~/$R/work/rnnt_best.pt" || { log "RNNT training did not finish"; exit 1; }
mkdir -p out/rnnt; gssh "cd ~/$R/work/rnnt && tar cf - evals.jsonl train.log dev_base.json best_ok.json 2>/dev/null" | tar xf - -C out/rnnt/ || true
tail -n 3 out/rnnt/evals.jsonl | tee -a $W/train_drive.log
