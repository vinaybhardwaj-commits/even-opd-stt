#!/bin/bash
# round C0: prompted training, synth 0.05, no relabel, no ext. Orchestrator 7 Dec 09:15 IST.
cd ~/oc/fable/v05-20261206/recipe; export PATH=$HOME/.local/bin:$PATH MODAL_PROFILE=${MODAL_PROFILE}
INIT=/home/eta/oc/fable/unified-v04-20261206/work/whisper/best; HP=/home/eta/oc/fable/v05-20261206/recipe/hints/hints_train.jsonl; G=~/oc/fable/modal-20261206/guard/mrun.sh
L=logs/drive_roundC0.log; log(){ echo "$(date +%H:%M:%S) $*" >> $L; }
for i in 1 2; do
  [ -e work/v06Ceval/TRAIN_DONE ] && break
  log "train link $i"
  ETA_GPU=A100-80GB:4 ETA_MAX_S=9000 $G v06Ceval-train-$i A100-80GB:4 2.5 even_stt_v06.py --job train --run v06Ceval --manifests full_eval_c2 --init $INIT --steps 4000 --eval-every 400 --hints $HP --prompt-frac 0.5 --wrong-frac 0.1 --synth-frac 0.05 --span-w 2.0 > logs/v06Ceval_$i.log 2>&1; log "link $i rc=$?"
  MODAL_PROFILE=${MODAL_PROFILE} ~/oc/fable/modal-20261206/venv/bin/modal volume ls eta-stt-data /home/oc/fable/v05-20261206/recipe/work/v06Ceval 2>/dev/null | grep -q TRAIN_DONE && { mkdir -p work/v06Ceval; touch work/v06Ceval/TRAIN_DONE; }
done
[ -e work/v06Ceval/TRAIN_DONE ] || { log "NO TRAIN_DONE, stop"; exit 1; }
log "TRAIN_DONE, evals"
M=/home/eta/oc/fable/v05-20261206/recipe/work/v06Ceval/best; HF=/home/eta/oc/fable/v05-20261206/recipe/hints/hints_frozen.jsonl
export ETA_GPU=A100-80GB ETA_MAX_S=3600
for s in 0 1 2; do $G v06C-ev$s A100-80GB 1.0 even_stt_v06.py --job eval --model $M --tag v06Ceval_plain --parts consults --shard $s/3 --guard 1 > logs/v06C_ev$s.log 2>&1 & done
for s in 0 1 2; do $G v06C-evh$s A100-80GB 1.0 even_stt_v06.py --job eval --model $M --tag v06Ceval_hints --parts consults --shard $s/3 --guard 1 --hints $HF > logs/v06C_evh$s.log 2>&1 & done
wait; log "EVAL_DONE (score next)"
