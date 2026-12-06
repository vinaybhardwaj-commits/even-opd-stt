. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# D4: Neon rewrite windows on the full index; v0.1 windows are matched and their Neon text reused, only NEW windows are cut and sent
$PY -B scripts/build_windows.py >> logs/build_windows.log 2>&1 || exit 1
$PY -B scripts/v3_seed_neon.py >> logs/neon_seed.out 2>&1 || exit 1
cat data/neon_seed_report.json | tee -a $W/train_drive.log
for k in 0 1 2; do ( OMP_NUM_THREADS=2 nice -n 8 $PY -B scripts/cut_windows.py $k 3 >> logs/cut_windows_run_$k.log 2>&1 ) & done; wait
for k in 0 1 2; do grep -q CUTW_DONE logs/cut_windows_$k.log || { echo "cut_windows $k not done"; exit 1; }; done
