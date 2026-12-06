#!/bin/bash
cd ~/oc/fable/gemini-audit-20261206; . ~/oc/fable/gcp_env.sh
echo "PID $$ mg2 start" >> status.log
nice -n 10 ~/oc/fable/sttft-v3-20261205/venv/bin/python -B partB_mg.py neon > logB_mg.log 2>&1
python3 -B summary.py >> status.log 2>&1; echo "mg2 job done" >> status.log
