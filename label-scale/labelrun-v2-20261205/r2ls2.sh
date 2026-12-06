#!/bin/bash
source ~/oc/fable/stt17-20261202/r2audio.sh
for p in audio bench clips counsel encounters lab whisper-buffer consult-clips; do
  n=$(timeout 60 rclone lsf --max-depth 1 ea:eta-audio/$p 2>/dev/null | wc -l); echo "$p top-level entries=$n"; timeout 60 rclone lsf --max-depth 1 ea:eta-audio/$p 2>/dev/null | head -3
done
