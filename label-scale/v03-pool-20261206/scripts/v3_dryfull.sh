M=$HOME/oc/fable/sttft-v3-20261205; export V3_W=$M/dryfull/ PYTHONDONTWRITEBYTECODE=1; cd $M/dryfull
$M/venv/bin/python -B $M/scripts/prep_index_v3.py && $M/venv/bin/python -B $M/scripts/build_windows.py && $M/venv/bin/python -B $M/scripts/v3_seed_neon.py && echo DRYFULL_DONE
