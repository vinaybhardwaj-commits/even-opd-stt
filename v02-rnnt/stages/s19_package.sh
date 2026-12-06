. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
ensure_vm; . state/gpu.env; R=oc/fable/sttft-v3-20261205
gssh "cd ~/$R && . venv/bin/activate && rm -rf out/pkg && mkdir -p out && bash scripts/hb_run.sh logs/hb_package.log python -B scripts/package_v02.py --enc work/winner.pt --heads work/rnnt_best.pt --base_dir data/base --out out/pkg --dev data/dev.jsonl --assets data/base --readme scripts/README_V02.md --n_real 6 --meta '{\"date\":\"$(date +%F)\",\"version\":\"v0.2\"}'" >> logs/package.log 2>&1
grep -q PACKAGE_DONE logs/package.log || { log "package/equivalence failed (see logs/package.log)"; exit 1; }
mkdir -p out/pkg; gsync $GPU_USER@$GPU_HOST:$R/out/pkg/ out/pkg/ || exit 1
cp scripts/README_V02.md out/pkg/README.md
