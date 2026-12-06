#!/bin/bash
# on the VM: bash scripts/remote_jobs.sh NAME ; prints JOB_OK / JOB_FAIL as the last line of work/NAME.log
cd ~/oc/fable/unified-v04-20261206; . venv/bin/activate; export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 LC_ALL=C.UTF-8 V3_W=$HOME/oc/fable/unified-v04-20261206/v3/; n=$1; mkdir -p work out; echo $$ > work/$n.pid
BASE=v3/data/base/base_ctc.pt
case $n in
 loadcheck) python -B scripts/train_conformer.py --work work/loadcheck --smoke --lang_check --epochs 3 --accum 1 --max_sec 120 --base $BASE --dev_n 8 && python - <<'PY'
import re,sys
L=[float(m.group(1)) for m in re.finditer(r'step \d+/\d+ loss ([0-9.]+)',open('work/loadcheck/train.log').read())]
T=open('work/loadcheck/train.log').read(); B=float(re.search(r'BASE dev loss ([0-9.]+)',T).group(1)); E=[float(x) for x in re.findall(r'EVAL step \d+ dev loss ([0-9.na]+)',T)]
# learning gate on IDENTICAL data: eval-mode dev loss of the fixed smoke clips (dv=tr[:4]) before vs after training. The logged step loss is a running mean over
# different shuffled batches (step 1 = 1 batch, later = mean of several), so comparing step losses is not a like-for-like test; it is printed for information only.
ok=len(L)>=3 and all(x==x for x in L+E) and len(E)>=1 and E[-1]<B and 'LANGCHECK OK' in T
print('LOADCHECK losses',L[:3],L[-3:],'same-clip dev loss base %.4f final %.4f'%(B,E[-1] if E else float('nan'))); print('LOADCHECK OK' if ok else 'LOADCHECK FAIL'); sys.exit(0 if ok else 1)
PY
 ;;
 train_whisper) python -B scripts/train_whisper.py --work work/whisper --model openai/whisper-large-v3 --bs 4 --accum 8 $([ -f work/whisper/last/state.json ] && echo --resume) ;;
 train_conformer) python -B scripts/train_conformer.py --work work/conformer --base $BASE --lr 5e-5 --epochs 3 --max_sec 300 --accum 3 $([ -f work/conformer/ckpt/last.pt ] && echo --resume) ;;
 decode_whisper) python -B scripts/decode_heldout.py whisper work/whisper/best out/ft_tx/v04_whisper ;;
 decode_conformer) python -B scripts/decode_heldout.py conformer work/conformer/ckpt/best.pt out/ft_tx/v04_conformer ;;
esac
rc=$?; [ $rc -eq 0 ] && echo JOB_OK || echo "JOB_FAIL rc=$rc"
