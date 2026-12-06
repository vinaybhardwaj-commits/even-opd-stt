#!/bin/bash
# decode the 572 held-out consults with each candidate; outputs out/v04_whisper/ and out/v04_conformer/ (same layout/format as whisperft-20261206/scripts/decode_eval.py + sttft-v3 decode_ft.py write; score with sttft-v3 scripts/score_v02.py and termmetrics-v2-20261206/run_v2.py).
# usage: eval_hook.sh whisper|conformer   (runs on the GPU VM after training). Heldout windows: ~/oc/fable/whisperft-20261206/data/heldout_eval.jsonl
echo "TODO-wire: $1 -> out/v04_$1 (format copied from whisperft decode_eval.py at wiring time)"
