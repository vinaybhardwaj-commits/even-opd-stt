#!/bin/bash
# runs ON the GPU node: bash scripts/remote_jobs.sh JOBNAME   (prints JOB_OK JOBNAME / JOB_FAIL JOBNAME)
cd ~/oc/fable/whisperft-20261206; . venv/bin/activate; export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1 LC_ALL=C.UTF-8
B=openai/whisper-large-v3-turbo; J=$1; mkdir -p work out_ho out_ggml
echo $$ > work/$J.pid
# heartbeat: touches work/hb_$J every 60 s while this job script lives (watchdog reads it; covers silent stages: filter, convert, evals)
( while kill -0 $$ 2>/dev/null; do date +%s > work/hb_$J; sleep 60; done ) >/dev/null 2>&1 &
case $J in
 decode_base)
   python -B scripts/decode_eval.py $B data/cand_dev.jsonl data/audio work/base_decode_dev.jsonl ${DBS:-64} && python -B scripts/decode_eval.py $B data/cand_train.jsonl data/audio work/base_decode_train.jsonl ${DBS:-64} ;;
 make_final) python -B scripts/make_final.py ;;
 smoke) rm -rf work/smoke_gpu; python -B scripts/train.py --smoke 8 --bs 4 --accum 1 --lr 2e-5 --warmup 0.25 --max_steps 10 --train data/train_final.jsonl --dev data/dev_final.jsonl --out work/smoke_gpu ;;
 train) python -B scripts/train.py --train data/train_final.jsonl --dev data/dev_final.jsonl --out work/run --bs ${BS:-16} --accum ${ACC:-2} --workers 10 ;;
 heldout)
   python -B scripts/decode_eval.py $B data/heldout_eval.jsonl data/audio_ho out_ho/base.jsonl ${DBS:-48} && \
   python -B scripts/decode_eval.py work/run/best data/heldout_eval.jsonl data/audio_ho out_ho/best.jsonl ${DBS:-48} && \
   python -B scripts/decode_eval.py work/run/final data/heldout_eval.jsonl data/audio_ho out_ho/final.jsonl ${DBS:-48} ;;
 convert)
   python -B ext/whisper.cpp/models/convert-h5-to-ggml.py work/run/best ext/whisper_openai out_ggml/ > work/convert.out 2>&1 && ls -la out_ggml/ggml-model.bin && \
   python -B - <<PY
import torch
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
m = WhisperForConditionalGeneration.from_pretrained("work/run/best", torch_dtype=torch.float16); m.save_pretrained("work/best_fp16", safe_serialization=True)
WhisperFeatureExtractor.from_pretrained("work/run/best").save_pretrained("work/best_fp16"); WhisperTokenizer.from_pretrained("work/run/best").save_pretrained("work/best_fp16")
print("FP16_SAVED")
PY
   ;;
 *) echo unknown job; false ;;
esac
rc=$?; [ $rc -eq 0 ] && echo "JOB_OK $J" || echo "JOB_FAIL $J rc=$rc"
