#!/bin/bash
# J1+J3 inputs -> Volume eta-stt-data (workspace ${MODAL_WORKSPACE}, profile ale). Paths mirror t4 under /home/oc/... No staging on t4 (disk), except stage/hf (already there).
export MODAL_PROFILE=ale; M=$HOME/oc/fable/modal-20261206/venv/bin/modal; V=eta-stt-data; F=$HOME/oc/fable; S=$HOME/oc/fable/modal-20261206/stage; E=$F/gcp-evac-20261206/eta-ft-gpu5/sttft-v3-20261205
put(){ echo "$(date +%T) put $1 -> $2"; $M volume put -f $V "$1" "$2" 2>&1 | grep -vi deprecat | tail -2; }
R=/home/oc/fable
put $F/sttft-v3-20261205/data/decode_segs.jsonl $R/sttft-v3-20261205/data/decode_segs.jsonl
put $E/work/winner.pt $R/sttft-v3-20261205/work/winner.pt
put $E/work/rnnt/ckpt/best_ok.pt $R/sttft-v3-20261205/work/rnnt_best.pt
put $F/sttft-v3-20261205/scripts/ $R/sttft-v3-20261205/scripts/
put $F/sttft-v3-20261205/data/dev.jsonl $R/sttft-v3-20261205/data/dev.jsonl
while read p; do put $p ${p/\/home\/eta/\/home}; done < $F/modal-20261206/logs/dev_audio_files.txt
put $F/sttft-v3-20261205/data/base/ $R/sttft-v3-20261205/data/base/
put $S/hf/ /home/.cache/huggingface/
put $F/sttft-v3-20261205/data/decode_audio/ $R/sttft-v3-20261205/data/decode_audio/
put $F/whisperft-20261206/data/heldout_eval.jsonl $R/whisperft-20261206/data/heldout_eval.jsonl
put $F/whisperft-20261206/data/heldout_uids.txt $R/whisperft-20261206/data/heldout_uids.txt
put $F/whisperft-20261206/out/hf_best_fp16/ $R/whisperft-20261206/work/best_fp16/
put $F/whisperft-ctx-20261206/out/lever_b/model_best_fp16/ $R/whisperft-ctx-20261206/out/lever_b/model_best_fp16/
put $F/whisperft-ctx-20261206/out/prompts.json $R/whisperft-ctx-20261206/out/prompts.json
put $F/whisperft-ctx-20261206/scripts/ $R/whisperft-ctx-20261206/scripts/
put $F/whisperft-20261206/data/audio_ho/ $R/whisperft-20261206/data/audio_ho/
echo UPLOAD_J1J3_DONE
