#!/bin/bash
# usage: score_windows.sh EVALDIR   (EVALDIR = pulled out/modal/eval_<tag>, holds windows_a0.jsonl).  Frozen scorer score_ctx.py (WER vs Saaras v4 text, tm2 recall, decoys), full and excluding the 81 same-room windows, + CER (cer.py).
set -e; F=$HOME/oc/fable; D=$1; P=$F/whisperft-20261206/venv/bin/python; EX=out/refute/lb-refute-data/heldout_windows_in_train.json; cd $F/whisperft-ctx-20261206
$P -B scripts/score_ctx.py v05=$D/windows_a0.jsonl --out $D/ctx_results > $D/score_full.log 2>&1
$P -B scripts/score_ctx.py v05=$D/windows_a0.jsonl --exclude-ids $EX --out $D/ctx_results_excl81 > $D/score_excl81.log 2>&1
$P -B $F/v05-20261206/recipe/scripts/cer.py $D/windows_a0.jsonl $EX > $D/cer.json
tail -n 12 $D/score_full.log $D/score_excl81.log; cat $D/cer.json
