#!/bin/bash
# re-runnable: interpret every consult that has a Mini transcript, then rescore everything
cd ~/oc/fable/nextevent-v2-20261205
PYTHONDONTWRITEBYTECODE=1 /home/eta/oc/llm-pool/.venv/bin/python -B run_interp_v2.py mini --workers 6
PYTHONDONTWRITEBYTECODE=1 python3 -B score_v2.py
