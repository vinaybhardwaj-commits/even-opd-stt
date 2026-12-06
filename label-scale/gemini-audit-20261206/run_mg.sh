#!/bin/bash
cd ~/oc/fable/gemini-audit-20261206; . ~/oc/fable/gcp_env.sh
PYB=~/oc/fable/sttft-v3-20261205/venv/bin/python
echo "PID $$ mg start" >> status.log
nice -n 10 $PYB -B partB_mg.py > logB_mg.log 2>&1 &
nice -n 10 $PYB -B partB_retry.py carbon > logB_retry.log 2>&1 &
wait; python3 -B summary.py >> status.log 2>&1; echo "mg job done" >> status.log
