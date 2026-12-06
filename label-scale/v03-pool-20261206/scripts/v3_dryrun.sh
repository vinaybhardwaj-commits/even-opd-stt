#!/bin/bash
# D3/D4 dry run of the data stage on 20 consults (old / category A / category C) in an isolated dir smoke20/ (V3_W). No Neon calls, no labeller calls, nothing written outside smoke20/. usage: v3_dryrun.sh [N]
N=${1:-20}; M=$HOME/oc/fable/sttft-v3-20261205; S=$M/smoke20; export V3_W=$S/ PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
PY=$M/venv/bin/python; cd $S || exit 1
echo "== dry run start $(date +%T) N=$N"
$PY -B $M/scripts/prep_index_v3.py --smoke $N || exit 1
$PY -B $M/scripts/build_windows.py || exit 1
$PY -B $M/scripts/v3_seed_neon.py || exit 1; cat data/neon_seed_report.json
$PY -B $M/scripts/merge_windows.py words || exit 1
$PY -B $M/scripts/v3_x3_list.py || exit 1
cat data/mw_words.txt <(echo) data/xw_hint_words.txt | sort -u > data/xw_all.txt
python3 -B $M/scripts/xlit_words.py data/xw_all.txt > logs/xlit_words_dry.log 2>&1 || exit 1
python3 -B $M/scripts/v3_x3_list.py; python3 -B $M/scripts/xlit3_words.py data/x3_need.jsonl > logs/xlit3_dry.log 2>&1 || exit 1
$PY -B $M/scripts/build_forms.py > logs/build_forms_dry.log 2>&1 || exit 1
$PY -B $M/scripts/merge_windows.py || exit 1
$PY -B $M/scripts/prepare_data.py || exit 1
$PY -B $M/scripts/v3_hours.py
$PY -B $M/scripts/cut_audio.py 0 1 || exit 1
$PY -B $M/scripts/build_dev_clin.py || exit 1
echo "== dry run done $(date +%T)"; ls -la data/utts.jsonl data/audio | head -5
