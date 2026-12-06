#!/bin/bash
# Lever A on t4's own T4 GPU (fallback: A100 VM eta-ft-gpu4 STOCKOUT in asia-northeast1-a on 6 Dec). Resumable; STOP file = clean exit. nice -n 10.
X=$HOME/oc/fable/whisperft-ctx-20261206; W=$HOME/oc/fable/whisperft-20261206; cd $W
export D=$X/scripts/decode_prompt.py CTX=$X/work FT=$W/out/hf_best_fp16 PJ=$X/out/prompts.json VENV=$W/venv DBS=${DBS:-16}
log(){ echo "$(date +%FT%T) $*" | tee -a $X/logs/driver.log; }
echo $$ > $X/state/driver.pid; log "local driver pid $$ (T4)"
for j in smoke a0 a1 a2 base_a1; do
  [ -f $X/state/STOP ] && { log STOP; exit 0; }
  [ -f $X/state/$j.done ] && continue
  rm -f $X/work/$j.log; log "job $j start"; nice -n 10 bash $X/scripts/ctx_jobs.sh $j > $X/work/$j.log 2>&1; r=$(grep -E "JOB_OK|JOB_FAIL" $X/work/$j.log | tail -n1)
  log "job $j: $r | $(tail -n2 $X/work/$j.log | cut -c1-160 | tr '\n' ' ')"
  case "$r" in JOB_OK*) touch $X/state/$j.done;; *) log "FAILED $j"; exit 1;; esac
done
mkdir -p $X/out; for f in ft_a0 ft_a1 ft_a2 base_a1; do cp $X/work/out/$f.jsonl $X/out/ 2>/dev/null; done
log "DECODES_DONE"; [ -f $X/scripts/score_ctx.py ] && $W/venv/bin/python -B $X/scripts/score_ctx.py > $X/logs/score_ctx.log 2>&1 && log "SCORED"
log "LEVER A DONE"; rm -f $X/state/driver.pid
