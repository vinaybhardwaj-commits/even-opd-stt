#!/bin/bash
# runs ON the GPU node under setsid nohup. LR sweep: 3 sequential runs, 2 epochs, 10% warmup + cosine, dev eval every 25 steps. Each run restarts from last.pt on a crash (max 4 tries). Then selects the winner.
W=~/oc/fable/sttft-v3-20261205; cd $W; . venv/bin/activate; export PYTHONDONTWRITEBYTECODE=1; unset SMOKE_TRAIN; mkdir -p work
PUB=""; [ -s data/public_ids.jsonl ] && PUB="--public data/public_ids.jsonl"
for LR in 3e-5 1e-4 3e-4; do
  WD=work/lr$LR; mkdir -p $WD; tries=0
  while [ ! -f $WD/TRAIN_DONE ] && [ $tries -lt 4 ] && [ ! -f work/STOP ]; do
    tries=$((tries+1)); R=""; [ -f $WD/ckpt/last.pt ] && R="--resume"
    python -B scripts/train_ctc.py --work $WD --audio data/audio --train data/train.jsonl --dev data/dev.jsonl $PUB --dev_clin data/dev_clin.json --base data/base/base_ctc.pt --lr $LR --epochs 2 --eval_every 25 --max_sec 100 --accum 12 $R >> $WD/train.out 2>&1
    [ -f $WD/TRAIN_DONE ] || sleep 20
  done
done
python -B scripts/select_winner.py --work work > work/select.out 2>&1
echo done > work/SWEEP_DONE
