. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
while [ -f $W/state/HOLD_s15 ]; do stopq75; log "s15 held (state/HOLD_s15 present)"; sleep 60; done
ensure_vm; . state/gpu.env; R=oc/fable/sttft-v3-20261205
# CTC-lattice alignment gate against the BASE model (fixed CER: matra errors now count, so more utterances may be dropped than in v0.1)
gssh "cd ~/$R && . venv/bin/activate && bash scripts/hb_run.sh logs/hb_align.log python -B scripts/align_score.py --work \$PWD --base data/base/base_ctc.pt --public data/public.jsonl" >> logs/align.log 2>&1
grep -q ALIGN_DONE logs/align.log || { log "align failed"; exit 1; }
for f in align_report.json align_scores.jsonl corrections.jsonl correction_decoys.jsonl train.jsonl dev.jsonl; do gsync $GPU_USER@$GPU_HOST:$R/data/$f data/$f || exit 1; done
cp data/align_report.json out/align_report.json
$PY - <<'PY'
import json,collections
h=collections.defaultdict(float)
for sp in ("train","dev"):
    for l in open("data/%s.jsonl"%sp): u=json.loads(l); h[(sp,u["lang"])]+=u["dur"]/3600
o={"%s_%s"%k:round(v,2) for k,v in sorted(h.items())}; o["train_total"]=round(sum(v for k,v in h.items() if k[0]=="train"),2); o["dev_total"]=round(sum(v for k,v in h.items() if k[0]=="dev"),2)
json.dump(o,open("out/data_hours_final.json","w"),indent=1); print("FINAL HOURS",json.dumps(o))
PY
