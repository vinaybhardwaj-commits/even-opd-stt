#!/bin/bash
source ~/oc/fable/stt17-20261202/r2audio.sh
rclone lsf --dirs-only ea:eta-audio 2>&1 | head -30
echo ---
rclone lsf --dirs-only ea:eta-audio/consult-clips 2>&1 | head -5
rclone lsf --dirs-only ea:eta-audio/consult-clips 2>&1 | wc -l
