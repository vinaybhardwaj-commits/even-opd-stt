. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# D4 (raised by coordinator to INR 25000 for labeller + Neon rewrites). Hard stop on actual spend is enforced by the driver loop.
python3 -B scripts/v3_cost_estimate.py
LAB_T=$(python3 -c "import json;print(json.load(open('data/label_cost_estimate.json'))['total_inr'])")
NEON_T=$(python3 -c "import json,os;p='data/neon_cost_estimate.json';print(json.load(open(p))['total_inr'] if os.path.exists(p) else 7600)")
T=$(python3 -c "print(round(max($LAB_T,13149)+$NEON_T))")
log "cost estimate: labeller ~13149 (regression; crude $LAB_T) + Neon rewrites $NEON_T = INR $T; gate INR 25000"
spend 0 label_estimate "point estimate INR $T (labeller+neon); price basis UNVERIFIED batch=50% of list"
python3 -c "import sys;sys.exit(0 if $T<25000 else 75)" || { log "GATE: estimate INR $T >= 25000: STOP and report (D4)"; exit 75; }
