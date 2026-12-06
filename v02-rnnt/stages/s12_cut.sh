. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
for k in 0 1 2; do ( OMP_NUM_THREADS=2 nice -n 8 $PY -B scripts/cut_audio.py $k 3 >> logs/cut_audio_run_$k.log 2>&1 ) & done; wait
for k in 0 1 2; do grep -q CUT_DONE logs/cut_audio_$k.log || { echo "cut_audio $k not done"; exit 1; }; done
$PY -B scripts/build_dev_clin.py >> logs/build_dev_clin.log 2>&1 || exit 1
