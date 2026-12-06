. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# utterances (<=20 s; long Saaras segments energy-split; numbers/clinical slots; labels attached); asserts: runs on the FULL index, no held-out
$PY -B scripts/v3_long_split.py merge >> logs/long_split_merge.log 2>&1
OMP_NUM_THREADS=2 nice -n 5 $PY -B scripts/prepare_data.py >> logs/prepare_data_run.log 2>&1 || exit 1
$PY -B scripts/v3_hours.py | tee -a $W/train_drive.log
