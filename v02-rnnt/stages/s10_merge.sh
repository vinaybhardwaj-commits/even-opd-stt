. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# F11/F13/F14 live in merge_windows.py, F15 (form table) in build_forms.py + prepare_data. Order: Latin words of Neon text + hint words -> IndicXlit top-1 and top-3 -> corpus form table -> merge
$PY -B scripts/merge_windows.py words >> logs/merge_words.log 2>&1 || exit 1
$PY -B scripts/v3_x3_list.py >> logs/x3_list.out 2>&1 || exit 1
cat data/mw_words.txt <(echo) data/xw_hint_words.txt | sort -u > data/xw_all.txt
OMP_NUM_THREADS=2 python3 -B scripts/xlit_words.py data/xw_all.txt >> logs/xlit_words_run.log 2>&1 || exit 1
python3 -B scripts/v3_x3_list.py >> logs/x3_list.out 2>&1
OMP_NUM_THREADS=2 python3 -B scripts/xlit3_words.py data/x3_need.jsonl >> logs/xlit3_run.log 2>&1 || exit 1
$PY -B scripts/build_forms.py >> logs/build_forms.log 2>&1 || exit 1
$PY -B scripts/merge_windows.py >> logs/merge_windows.log 2>&1 || exit 1
cat data/merge_report.json | tee -a $W/train_drive.log
