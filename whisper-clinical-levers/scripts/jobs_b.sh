#!/bin/bash
# ON the VM: bash ctxb/scripts/jobs_b.sh JOB (smoke|train|heldout). cwd = ~/oc/fable/whisperft-20261206 (data, venv). Prints JOB_OK/JOB_FAIL.
cd ~/oc/fable/whisperft-20261206; . venv/bin/activate; export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1 LC_ALL=C.UTF-8
J=$1; C=ctxb; S=$C/scripts; mkdir -p work $C/out; echo $$ > work/b_$J.pid
( while kill -0 $$ 2>/dev/null; do date +%s > work/hb_b_$J; sleep 60; done ) >/dev/null 2>&1 &
python -B -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 9)" || { echo "JOB_FAIL $J rc=9 no CUDA"; exit 9; }
case $J in
 smoke) rm -rf work/smoke_b; python -B $S/train_clin.py --smoke 12 --bs 4 --accum 1 --lr 2e-5 --warmup 0.25 --max_steps 10 --model work/init_best_fp16 --out work/smoke_b ;;
 train) python -B $S/train_clin.py --train data/train_final.jsonl --dev data/dev_final.jsonl --model work/init_best_fp16 --out work/runb --bs ${BS:-16} --accum ${ACC:-2} --workers 10 --epochs 1 --lr 5e-6 ;;
 heldout)
   python -B $S/decode_prompt.py work/runb/best data/heldout_eval.jsonl data/audio_ho $C/prompts.json a0 $C/out/b_a0.jsonl ${DBS:-48} && \
   python -B $S/decode_prompt.py work/runb/best data/heldout_eval.jsonl data/audio_ho $C/prompts.json a1 $C/out/b_a1.jsonl ${DBS:-48} ;;
 a0|a1|a2) python -B $S/decode_prompt.py work/init_best_fp16 data/heldout_eval.jsonl data/audio_ho $C/prompts.json $J $C/out/ft_$J.jsonl ${DBS:-16} ;;
 base_a1) python -B $S/decode_prompt.py openai/whisper-large-v3-turbo data/heldout_eval.jsonl data/audio_ho $C/prompts.json a1 $C/out/base_a1.jsonl ${DBS:-16} ;;
 *) false ;;
esac
rc=$?; [ $rc -eq 0 ] && echo "JOB_OK $J" || echo "JOB_FAIL $J rc=$rc"
