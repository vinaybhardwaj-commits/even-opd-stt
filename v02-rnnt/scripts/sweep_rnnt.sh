#!/bin/bash
# runs ON the GPU node under setsid nohup. v0.2 stage B: train the RNNT heads on the frozen stage-A winner encoder (work/winner.pt).
W=~/oc/fable/sttft-v3-20261205; cd $W; . venv/bin/activate; export PYTHONDONTWRITEBYTECODE=1; mkdir -p work/rnnt
PUB=""; [ -s data/public_ids.jsonl ] && PUB="--public data/public_ids.jsonl"
tries=0
while [ ! -f work/rnnt/TRAIN_DONE ] && [ $tries -lt 4 ] && [ ! -f work/STOP ]; do
  tries=$((tries+1)); R=""; [ -f work/rnnt/ckpt/last.pt ] && R="--resume"
  bash scripts/hb_run.sh logs/hb_trainB.log python -B scripts/train_rnnt.py --work work/rnnt --audio data/audio --train data/train.jsonl --dev data/dev.jsonl $PUB --enc work/winner.pt --base_heads data/base/base_rnnt_heads.pt --base_dir data/base --fleurs_dev_per_lang 150 --lr 3e-4 --epochs 3 --eval_frac 0.10 --warm_frac 0.10 --max_sec 200 --accum 2 $R >> work/rnnt/train.out 2>&1
  [ -f work/rnnt/TRAIN_DONE ] || sleep 20
done
# rnnt_best.pt: best_ok.pt whenever it exists (also after a STOP/partial run), else final.pt, else the heads in last.pt
if [ -s work/rnnt/ckpt/best_ok.pt ]; then cp work/rnnt/ckpt/best_ok.pt work/rnnt_best.pt; echo "rnnt_best = best_ok" > work/rnnt_best.src
elif [ -s work/rnnt/ckpt/final.pt ]; then cp work/rnnt/ckpt/final.pt work/rnnt_best.pt; echo "rnnt_best = final (no best_ok: FLEURS guard never passed)" > work/rnnt_best.src
elif [ -s work/rnnt/ckpt/last.pt ]; then python -B -c "import torch;torch.save(torch.load('work/rnnt/ckpt/last.pt',map_location='cpu')['heads'],'work/rnnt_best.pt')" && echo "rnnt_best = last.pt heads" > work/rnnt_best.src
fi
echo done > work/RNNT_DONE
