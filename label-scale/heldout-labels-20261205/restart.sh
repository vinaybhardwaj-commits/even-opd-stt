#!/bin/bash
cd ~/oc/fable/heldout-labels-20261205
for S in ho1 ho2; do python3 -B pipeline.py collect $S h >> recollect.log 2>&1; done
for S in ho1 ho2; do setsid nohup nice -n 10 python3 -B runset.py $S >> runset_$S.log 2>&1 < /dev/null & done
