#!/bin/bash
cd ~/oc/fable/gemini-audit-20261206
. ~/oc/fable/gcp_env.sh
PYB=~/oc/fable/sttft-v3-20261205/venv/bin/python
echo "PID $$ start $(date)" >> status.log
for m in neon carbon; do
  nice -n 10 python3 -B partA.py $m > logA_$m.log 2>&1 &
  nice -n 10 python3 -B partC.py $m > logC_$m.log 2>&1 &
  nice -n 10 $PYB -B partB.py $m > logB_$m.log 2>&1 &
done
wait
python3 -B summary.py >> status.log 2>&1
echo "ALL DONE $(date)" >> status.log
