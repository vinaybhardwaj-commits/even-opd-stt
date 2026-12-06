. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
OMP_NUM_THREADS=2 python3 -B scripts/v3_universe.py || exit 1
[ -s labeler/plan_new.json ] || python3 -B scripts/v3_build_terms.py || exit 1      # plan ids (n0001..) are tied to prepped audio: never regenerate once it exists
python3 -B scripts/v3_labeler_setup.py || exit 1
cat data/universe_report.json | head -60
