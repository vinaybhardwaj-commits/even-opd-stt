#!/bin/bash
# on the VM: bash launch_b.sh NAME -> running|finished|launched (relaunches a job whose process died with no JOB_OK/JOB_FAIL)
cd ~/oc/fable/whisperft-20261206; n=$1; mkdir -p work; L=work/b_$n.log
if grep -qE "JOB_OK|JOB_FAIL" $L 2>/dev/null; then echo finished; exit 0; fi
if [ -f work/b_$n.pid ] && kill -0 $(cat work/b_$n.pid) 2>/dev/null; then echo running; exit 0; fi
[ -f $L ] && mv $L $L.prev.$(date +%s)
setsid nohup bash ctxb/scripts/jobs_b.sh $n > $L 2>&1 < /dev/null &
echo launched
