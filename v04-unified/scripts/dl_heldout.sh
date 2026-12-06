#!/bin/bash
# download held-out consult audio read-only from R2 (rclone) into data/heldout_audio/<uid>.flac ; resumable
cd ~/oc/fable/unified-v04-20261206; mkdir -p data/heldout_audio; source ~/oc/fable/stt17-20261202/r2audio.sh
dl(){ u=$1; k=$2; [ -s data/heldout_audio/$u.flac ] || { [ -n "$k" ] && rclone copyto "ea:eta-audio/$k" data/heldout_audio/$u.flac.tmp 2>/dev/null && mv data/heldout_audio/$u.flac.tmp data/heldout_audio/$u.flac; }; }
export -f dl; cat state/dl_heldout.txt | xargs -P 6 -L1 bash -c 'dl "$0" "$1"'
echo "DL_DONE $(ls data/heldout_audio/*.flac 2>/dev/null | wc -l)"
