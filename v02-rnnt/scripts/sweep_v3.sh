#!/bin/bash
# runs ON the GPU node under setsid nohup. v0.2 stage A: CTC LR sweep 1e-4 and 3e-4 from the BASE model, 3 epochs, 10% warmup + cosine, eval every 10% of the steps. Each run restarts from last.pt on a crash (max 4 tries). Then selects the winner (lowest dev CER, FLEURS <= +10% of base).
W=~/oc/fable/sttft-v3-20261205; cd $W; . venv/bin/activate; export PYTHONDONTWRITEBYTECODE=1; unset SMOKE_TRAIN; mkdir -p work
PUB=""; [ -s data/public_ids.jsonl ] && PUB="--public data/public_ids.jsonl"
for LR in 1e-4 3e-4; do
  WD=work/lr$LR; mkdir -p $WD; tries=0
  while [ ! -f $WD/TRAIN_DONE ] && [ $tries -lt 4 ] && [ ! -f work/STOP ]; do
    tries=$((tries+1)); R=""; [ -f $WD/ckpt/last.pt ] && R="--resume"
    bash scripts/hb_run.sh logs/hb_trainA.log python -B scripts/train_ctc.py --work $WD --audio data/audio --train data/train.jsonl --dev data/dev.jsonl $PUB --dev_clin data/dev_clin.json --base data/base/base_ctc.pt --lr $LR --epochs 3 --eval_frac 0.10 --warm_frac 0.10 --max_sec 100 --accum 12 $R >> $WD/train.out 2>&1
    [ -f $WD/TRAIN_DONE ] || sleep 20
  done
done
python -B scripts/select_winner.py --work work > work/select.out 2>&1
echo done > work/SWEEP_DONE
