#!/bin/bash
cd ~/oc/fable/unified-v04-20261206; n=$1; mkdir -p work
if grep -qE "JOB_OK|JOB_FAIL" work/$n.log 2>/dev/null; then echo finished; exit 0; fi
if [ -f work/$n.pid ] && kill -0 $(cat work/$n.pid) 2>/dev/null; then echo running; exit 0; fi
[ -f work/$n.log ] && mv work/$n.log work/$n.log.prev.$(date +%s)
setsid nohup bash scripts/remote_jobs.sh $n > work/$n.log 2>&1 < /dev/null &
echo launched
