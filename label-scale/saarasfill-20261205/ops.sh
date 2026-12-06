#!/bin/bash
W=~/oc/fable/saarasfill-20261205
while true; do
  d=$(tail -n1 ~/oc/fable/labelrun-v2-20261205/drive.log | cut -c1-160)
  c=$(grep -c "DRIVE COMPLETE" ~/oc/fable/labelrun-v2-20261205/drive.log)
  s=$(tail -n1 ~/oc/fable/sttft-20261205/train_drive.log | cut -c1-160)
  if CLOUDSDK_ACTIVE_CONFIG_NAME=evenprod timeout 60 ~/google-cloud-sdk/bin/gcloud auth print-access-token >/dev/null 2>&1; then g=ok; else g=fail; fi
  n=$(( $(wc -l < $W/manifest.tsv) - 1 ))
  echo "$(date +%FT%T) drive.log[complete_seen=$c]: $d | train_drive.log: $s | gcloud token: $g | fill manifest rows $n" >> $W/OPS.log
  if [ "$g" = fail ]; then echo "$(date +%FT%T) TOKEN FAIL - stopping fill.py" >> $W/OPS.log; pkill -f "saarasfill-20261205/fill.py|fill.py$"; exit 0; fi
  pgrep -f "fill.py" >/dev/null || { echo "$(date +%FT%T) fill.py finished; ops watch ends" >> $W/OPS.log; exit 0; }
  sleep 1200
done
