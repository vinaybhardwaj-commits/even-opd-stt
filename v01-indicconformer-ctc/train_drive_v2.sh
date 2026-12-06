#!/bin/bash
# t4 driver: waits for the v2 labels, then runs everything end to end. Resumable (state/<step>.done), survives bridge drops (run under setsid nohup).
# Usage: setsid nohup bash train_drive.sh >> train_drive.log 2>&1 < /dev/null &      Stop it cleanly: touch ~/oc/fable/sttft-v2-20261205/state/STOP
W=$HOME/oc/fable/sttft-v2-20261205; LAB=$HOME/oc/fable/labelrun-v2-20261205; cd $W; mkdir -p state logs out
export PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/google-cloud-sdk/bin:$HOME/.local/bin:$PATH CLOUDSDK_ACTIVE_CONFIG_NAME=etasa
PY=$W/venv/bin/python; LLMPY=$HOME/oc/llm-pool/.venv/bin/python
log(){ echo "$(date +%FT%T) $*"; }
done_(){ [ -f state/$1.done ]; }; mark(){ touch state/$1.done; log "STEP DONE $1"; }
stopq(){ [ -f state/STOP ] && { log "STOP file present, exiting"; exit 0; }; }
CAP_INR=100000; USD_INR=85; PRIOR_INR=12000   # v1 rentals (conservative estimate) count against the 100k cap
gssh(){ . state/gpu.env; ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ConnectTimeout=20 $GPU_USER@$GPU_HOST "export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1; $*"; }
gsync(){ . state/gpu.env; rsync -aL --partial -e "ssh -i $GPU_KEY -o StrictHostKeyChecking=no -o ServerAliveInterval=30" "$@"; }
gpu_cost_inr(){ . state/gpu.env; T1=${GPU_T1:-$(date +%s)}; python3 -c "print(round(($T1-$GPU_T0)/3600*$GPU_RATE_USD_H*$USD_INR))"; }
log "driver start pid $$"
# ---------- 0. wait for labels (drive.log final line)
until grep -q "DRIVE COMPLETE" $LAB/drive.log 2>/dev/null; do stopq; sleep 300; done
if ! done_ labels; then log "labels complete: $(grep 'DRIVE COMPLETE' $LAB/drive.log | tail -1)"; sleep 30; md5sum $LAB/labels.jsonl $LAB/split.tsv > state/labels.md5; mark labels; fi
# ---------- 1. CPU-side data (t4)
if ! done_ index;  then $PY -B scripts/prep_index.py   >> logs/driver_prep.log 2>&1 && mark index  || { log "prep_index failed"; exit 1; }; fi
if ! done_ utts;   then OMP_NUM_THREADS=2 nice -n 5 $PY -B scripts/prepare_data.py >> logs/driver_prep.log 2>&1 && mark utts || { log "prepare_data failed"; exit 1; }; fi
if ! done_ cut;    then rm -f logs/cut_audio_?.log; for k in 0 1 2; do (OMP_NUM_THREADS=2 nice -n 8 $PY -B scripts/cut_audio.py $k 3 >> logs/driver_cut.log 2>&1 &) ; done
  while [ $(ls logs/cut_audio_?.log 2>/dev/null | xargs -r grep -l CUT_DONE | wc -l) -lt 3 ]; do stopq; sleep 120; done; mark cut; fi
if ! done_ public; then [ -s data/public.jsonl ] && grep -q PUBLIC_DONE logs/public_data.log || OMP_NUM_THREADS=2 nice -n 8 $PY -B scripts/public_data.py >> logs/driver_prep.log 2>&1; mark public; fi
if ! done_ hints;  then OMP_NUM_THREADS=2 $PY -B scripts/prep_hints.py >> logs/driver_prep.log 2>&1 && OMP_NUM_THREADS=2 nice -n 5 venv_xlit/bin/python -B scripts/xlit_batch.py data/xlit_in_hints.jsonl data/dev_clin.json data/xlit_cache.jsonl >> logs/driver_prep.log 2>&1 && mark hints || { log "hints failed"; exit 1; }; fi
$PY -B scripts/build_eval.py >> logs/driver_prep.log 2>&1
if ! done_ decaudio; then OMP_NUM_THREADS=2 nice -n 5 $PY -B scripts/prep_decode_audio.py >> logs/driver_decode.log 2>&1; mark decaudio; fi   # incremental; re-run again before decode for newly produced mini_tx
# ---------- 2. GPU
until done_ gpu; do stopq
  bash scripts/provision_gpu.sh >> logs/provision.log 2>&1; rc=$?
  if [ $rc -eq 0 ]; then mark gpu; else log "GPU PROVISIONING BLOCKED (rc $rc): needs a working gcloud login (evenprod) or a fresh E2E token; retry in 15 min. See logs/provision.log"; touch state/NEEDS_GPU_CREDENTIALS; sleep 900; fi
done; rm -f state/NEEDS_GPU_CREDENTIALS
. state/gpu.env; log "GPU node $GPU_NAME $GPU_TYPE $GPU_ZONE $GPU_HOST rate USD $GPU_RATE_USD_H/h"
python3 -c "import json,time;open('spend.jsonl','a').write(json.dumps({'t':time.strftime('%FT%T'),'inr':0,'what':'gpu_rental_start','note':'$GPU_NAME $GPU_TYPE $GPU_ZONE rate USD $GPU_RATE_USD_H/h (UNVERIFIED list price)'})+'\n')"
stop_vm(){ . state/gpu.env; log "stopping $GPU_NAME (trap/exit)"; gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1; }
trap 'rc=$?; if [ -f state/gpu.env ] && ! done_ gpu_released; then log "driver exit rc=$rc before GPU release"; stop_vm; fi' EXIT
. state/gpu.env; ST=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format='get(status)' 2>/dev/null)
if [ "$ST" != RUNNING ]; then log "starting stopped VM $GPU_NAME (was $ST)"; for t in $(seq 1 45); do gcloud compute instances start $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1 && break; log "VM start try $t failed (stockout?)"; sleep 60; done
  NIP=$(gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format='get(networkInterfaces[0].accessConfigs[0].natIP)'); sed -i "s/^GPU_HOST=.*/GPU_HOST=$NIP/" state/gpu.env; fi
(setsid nohup bash scripts/gpu_watchdog.sh $$ 1800 >> logs/watchdog.log 2>&1 < /dev/null &)
for i in $(seq 1 40); do gssh "echo up" >/dev/null 2>&1 && break; sleep 15; done
# ---------- 3. ship + env + align + train (GPU node)
if ! done_ ship; then gssh "mkdir -p ~/oc/fable/sttft-v2-20261205/{scripts,data,logs,work}; cd ~/oc/fable/sttft-v2-20261205; rm -f venv; find data -maxdepth 1 -type l -delete" && \
  gsync scripts/ $GPU_USER@$GPU_HOST:oc/fable/sttft-v2-20261205/scripts/ && gsync data/base data/audio data/public_audio data/train.jsonl data/dev.jsonl data/public_ids.jsonl data/align_report.json data/decode_audio data/decode_segs.jsonl data/utts.jsonl data/public.jsonl data/hints.json data/dev_clin.json data/xlit_cache.jsonl data/lexicon_v1.json data/index.jsonl data/control_pool.json data/eta_number_words.py $GPU_USER@$GPU_HOST:oc/fable/sttft-v2-20261205/data/ && \
  for f in scripts/*.py; do a=$(md5sum $f | cut -d' ' -f1); b=$(gssh "md5sum ~/oc/fable/sttft-v2-20261205/$f" | cut -d' ' -f1); [ "$a" = "$b" ] || { log "MD5 MISMATCH $f"; exit 1; }; done && mark ship || { log "ship failed"; exit 1; }; fi
if ! done_ env; then gssh "cd ~/oc/fable/sttft-v2-20261205 && bash scripts/gpu_env_setup.sh" >> logs/gpu_env.log 2>&1 && grep -q GPU_ENV_OK logs/gpu_env.log && mark env || { log "env failed"; exit 1; }; fi
# preprocessor.ts is part of the HF asset dir; ship it for packaging
gssh "mkdir -p ~/oc/fable/sttft-v2-20261205/data/base" ; gsync -L $(ls -d ~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*/assets/preprocessor.ts) $GPU_USER@$GPU_HOST:oc/fable/sttft-v2-20261205/data/base/
gssh "cd ~/oc/fable/sttft-v2-20261205/data && mkdir -p hfsnap && ln -sfn ../base hfsnap/assets && ls -L hfsnap/assets/preprocessor.ts"
if ! done_ align; then gssh "cd ~/oc/fable/sttft-v2-20261205 && . venv/bin/activate && python -B scripts/align_score.py --work \$PWD --base data/base/base_ctc.pt --public data/public.jsonl" >> logs/align.log 2>&1 && grep -q ALIGN_DONE logs/align.log && mark align || { log "align failed"; exit 1; }; fi
cp data/align_report.json out/align_report.json
if ! done_ train; then
  # NOTE: model_ctc loads base weights from data/base/base_ctc.pt (exported once from the public ONNX assets); the HF assets are NOT needed on the GPU node except preprocessor.ts+vocab (shipped)
  gssh "cd ~/oc/fable/sttft-v2-20261205 && (pgrep -f \"[s]weep_v2.sh\" >/dev/null || (setsid nohup bash scripts/sweep_v2.sh > work/sweep.out 2>&1 < /dev/null &)); sleep 2; echo launched"
  log "training launched on GPU node; polling"
  while true; do stopq
    if gssh "test -f ~/oc/fable/sttft-v2-20261205/work/SWEEP_DONE" 2>/dev/null; then break; fi
    c=$(( $(gpu_cost_inr) + PRIOR_INR )); if [ "$c" -gt 75000 ]; then log "GPU spend INR $c > 75000 guard: asking trainer to stop"; gssh "touch ~/oc/fable/sttft-v2-20261205/work/STOP"; fi
    gssh "tail -qn1 \$(ls -t ~/oc/fable/sttft-v2-20261205/work/lr*/train.log | head -1)" 2>/dev/null | sed "s/^/trainlog: /" | tail -1; sleep 600
  done; mark train; fi
gssh "cd ~/oc/fable/sttft-v2-20261205/work && tar cf - sweep_result.json lr*/evals.jsonl lr*/train.log lr*/dev_base.json lr*/best_clin.json lr*/best_ok.json 2>/dev/null" | tar xf - -C out/ ; true
# ---------- 4. decode held-out (needs mini_tx audio prepared on t4)
if ! done_ decode; then OMP_NUM_THREADS=2 nice -n 5 $PY -B scripts/prep_decode_audio.py >> logs/driver_decode.log 2>&1
  gsync data/decode_audio data/decode_segs.jsonl $GPU_USER@$GPU_HOST:oc/fable/sttft-v2-20261205/data/ && \
  gssh "cd ~/oc/fable/sttft-v2-20261205 && . venv/bin/activate && rm -rf data/ft_tx_smoke && python -B scripts/decode_ft.py --ckpt work/winner.pt --mode both --out data/ft_tx_smoke --audio data/decode_audio --segs data/decode_segs.jsonl --hints data/hints.json --xlit data/xlit_cache.jsonl --limit 5" >> logs/decode_smoke.log 2>&1 && \
  gssh "cd ~/oc/fable/sttft-v2-20261205 && python3 -B scripts/check_smoke.py data/ft_tx_smoke" >> logs/decode_smoke.log 2>&1 && grep -q SMOKE_OK logs/decode_smoke.log && \
  gssh "cd ~/oc/fable/sttft-v2-20261205 && . venv/bin/activate && python -B scripts/decode_ft.py --ckpt work/winner.pt --mode both --out data/ft_tx --audio data/decode_audio --segs data/decode_segs.jsonl --hints data/hints.json --xlit data/xlit_cache.jsonl" >> logs/decode.log 2>&1 && grep -q DECODE_DONE logs/decode.log && \
  gssh "cd ~/oc/fable/sttft-v2-20261205 && . venv/bin/activate && python -B scripts/decode_ft.py --ckpt data/base/base_ctc.pt --mode ctcbase --out data/ft_tx --audio data/decode_audio --segs data/decode_segs.jsonl --hints data/hints.json --xlit data/xlit_cache.jsonl" >> logs/decode.log 2>&1 && \
  mkdir -p data/ft_tx && gsync $GPU_USER@$GPU_HOST:oc/fable/sttft-v2-20261205/data/ft_tx/ data/ft_tx/ && mark decode || { log "decode failed"; exit 1; }; fi
# ---------- 5. package, then release the GPU
if ! done_ package; then gssh "cd ~/oc/fable/sttft-v2-20261205 && . venv/bin/activate && PRE_TS=data/base/preprocessor.ts python -B scripts/package.py --ckpt work/winner.pt --base_dir data/base --out out/pkg --meta '{\"date\":\"$(date +%F)\"}'" >> logs/package.log 2>&1
  mkdir -p out/pkg && gsync $GPU_USER@$GPU_HOST:oc/fable/sttft-v2-20261205/out/pkg/ out/pkg/ && cp scripts/README_MINI.md out/pkg/README.md && mark package; fi
if ! done_ gpu_released; then
  gsync $GPU_USER@$GPU_HOST:oc/fable/sttft-v2-20261205/work/winner.pt out/best.pt
  export GPU_T1=$(date +%s); C=$(gpu_cost_inr)
  gssh "sudo shutdown -h +1" ; sleep 90
  if [ "$GPU_KIND" = gcp ]; then gcloud compute instances stop $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra >> logs/provision.log 2>&1; gcloud compute instances describe $GPU_NAME --zone=$GPU_ZONE --project=clinical-infra --format='get(status)' >> logs/provision.log 2>&1; fi
  python3 -c "import json,time;open('spend.jsonl','a').write(json.dumps({'t':time.strftime('%FT%T'),'inr':$C,'what':'gpu_rental_total','note':'$GPU_NAME stopped (never deleted); est from list price'})+'\n')"
  log "GPU released (stopped); rental estimate INR $C"; mark gpu_released; fi
# ---------- 6. evaluation on the FROZEN eval v2 (copy with path+engine registration only; see evalrun/PATCH.diff)
if ! done_ eval; then cd evalrun
  $PY -B ../scripts/seed_saaras_fill.py >> ../logs/eval_interp_saaras_fill.log 2>&1
  for E in ft_v2_nohint ft_v2_hint mini mini_ctc_base saaras_fill; do $LLMPY -B run_interp_v2.py $E --workers 6 >> ../logs/eval_interp_$E.log 2>&1; done
  python3 -B score_v2.py >> ../logs/eval_score.log 2>&1; cd ..
  python3 -c "
import json;t=0
for l in open('evalrun/spend.jsonl'): t+=json.loads(l)['inr']
open('spend.jsonl','a').write(json.dumps({'t':'$(date +%FT%T)','inr':round(t),'what':'eval_llm_interpreter','note':'ft_v2_nohint ft_v2_hint (+mini top-up), evalrun/spend.jsonl'})+'\n')"
  $PY -B scripts/term_metrics.py >> logs/term_metrics.log 2>&1; cp evalrun/results_v2.md out/results_v2_ft.md; cp evalrun/scores_v2.json out/; mark eval; fi
log "ALL DONE. outputs in $W/out (pkg/*.nemo, onnx_dropin, results_v2_ft.md, term_metrics.md)"
