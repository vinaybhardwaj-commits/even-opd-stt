. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# D3: training index = universe (held-out/test patients excluded) + merged labels; canary-hit consults removed; hard asserts inside (no held-out uid/patient, no test patient)
$PY -B scripts/prep_index_v3.py >> logs/prep_index_run.log 2>&1 || exit 1
cat data/index_report.json | tee -a $W/train_drive.log
$PY - <<'PY'
import json;r=json.load(open("data/index_report.json"));assert r["index_total"]>=1800,r
PY
