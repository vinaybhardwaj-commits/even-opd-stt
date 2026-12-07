#!/bin/bash
# usage: run_retx.sh canary|full   (Vertex BATCH, hard cap INR 5,000 for the whole retx step, spend ledger work/retx/spend.jsonl). Log work/retx/RUN.log; RETX_DONE when finished.
cd ~/oc/fable/v05-20261206/rxfix/work && source env.sh; RUN=$1; L=retx/$RUN.log; echo "$(date +%T) start $RUN" >> $L
if [ "$RUN" = canary ]; then $PY retx.py mk canary 50 >> $L 2>&1 || exit 1; else $PY retx.py mk full >> $L 2>&1 || exit 1; fi
$PY retx.py submit $RUN >> $L 2>&1 || exit 1
while true; do sleep 60; S=$($PY retx.py poll $RUN 2>&1 | tee -a $L | tail -1); case "$S" in *SUCCEEDED*) break;; *FAILED*|*CANCELLED*|*EXPIRED*) echo "job failed" >> $L; exit 1;; esac; done
$PY retx.py collect $RUN >> $L 2>&1 && $PY retx.py apply $RUN >> $L 2>&1 && echo "$(date +%T) RETX_DONE $RUN" >> $L
