#!/bin/bash
cd ~/oc/fable/gemini-audit-20261206
echo "PID $$ mg26 start" >> status.log
nice -n 10 ~/oc/fable/sttft-v3-20261205/venv/bin/python -B partB_mg26.py neon > logB_mg26.log 2>&1
python3 -B summary.py >> status.log 2>&1; echo "mg26 job done" >> status.log
