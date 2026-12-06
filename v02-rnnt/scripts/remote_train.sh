#!/bin/bash
# runs ON the GPU node under setsid nohup; restarts training from last.pt until TRAIN_DONE exists (survives crashes; bridge drops cannot touch it)
W=~/oc/fable/sttft-v3-20261205; cd $W; . venv/bin/activate; export PYTHONDONTWRITEBYTECODE=1
mkdir -p work; tries=0
while [ ! -f work/TRAIN_DONE ] && [ $tries -lt 6 ]; do
  tries=$((tries+1)); R=""; [ -f work/ckpt/last.pt ] && R="--resume"
  PUB=""; [ -s data/public_ids.jsonl ] && PUB="--public data/public_ids.jsonl"
  python -B scripts/train_ctc.py --work work --audio data/audio --train data/train.jsonl --dev data/dev.jsonl $PUB --base data/base/base_ctc.pt $R $TRAIN_ARGS >> work/train.out 2>&1
  [ -f work/TRAIN_DONE ] || sleep 20
done
