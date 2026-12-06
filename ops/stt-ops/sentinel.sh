#!/bin/bash
# loop every 120 s; start: cd ~/oc/fable/stt-ops-20261206 && setsid nohup bash sentinel.sh >/dev/null 2>&1 &
cd "$(dirname "$0")"; mkdir -p state; echo $$ > state/sentinel.pid
while true; do python3 -I sentinel.py >> state/sentinel.out 2>&1; date +%FT%T > state/sentinel.hb; sleep 120; done
