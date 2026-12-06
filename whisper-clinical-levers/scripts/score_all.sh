#!/bin/bash
# Scores every variant twice: all held-out English windows, and excluding the 81 windows whose audio overlaps training audio (lb-refute-data F1).
X=$HOME/oc/fable/whisperft-ctx-20261206; cd $X; P=$HOME/oc/fable/whisperft-20261206/venv/bin/python; EX=out/refute/lb-refute-data/heldout_windows_in_train.json
V="ft_a0=out/ft_a0.jsonl ft_a1=out/ft_a1.jsonl ft_a2=out/ft_a2.jsonl b_a0=out/b_a0.jsonl b_a1=out/b_a1.jsonl"
$P -B scripts/score_ctx.py $V --out out/ctx_results > logs/score_all_full.log 2>&1
$P -B scripts/score_ctx.py $V --exclude-ids $EX --out out/ctx_results_excl81 > logs/score_all_excl.log 2>&1
tail -n1 logs/score_all_full.log logs/score_all_excl.log
