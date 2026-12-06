#!/bin/bash
# J2 inputs -> Volume eta-stt-data (profile ale). Whole audio dirs (file counts match files.txt within ~5%). No staging on t4.
export MODAL_PROFILE=ale; M=$HOME/oc/fable/modal-20261206/venv/bin/modal; V=eta-stt-data; F=$HOME/oc/fable; U=$F/unified-v04-20261206; R=/home/oc/fable
put(){ echo "$(date +%T) put $1 -> $2"; $M volume put -f $V "$1" "$2" 2>&1 | grep -vi deprecat | tail -2; }
put $U/scripts/ $R/unified-v04-20261206/scripts/
for f in train.jsonl dev.jsonl latin_spm.model latin_spm.vocab heldout_572.txt heldout600.tsv; do put $U/data/$f $R/unified-v04-20261206/data/$f; done
put $F/modal-20261206/patches/ $R/unified-v04-20261206/scripts/
put $U/data/heldout_audio/ $R/unified-v04-20261206/data/heldout_audio/
put $F/v03-pool-20261206/data/audio/ $R/v03-pool-20261206/data/audio/
put $F/sttft-v3-20261205/data/audio/ $R/sttft-v3-20261205/data/audio/
put $F/whisperft-20261206/data/audio/ $R/whisperft-20261206/data/audio/
echo UPLOAD_J2_DONE
