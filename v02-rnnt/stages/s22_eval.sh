. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# D8: same 572 consults. New engines v02_ctc and v02_rnnt run 3x through the frozen outcome interpreter; the baselines' interpreter outputs (same prompt/model/consults) are the v0.1 runs.
$PY -B scripts/build_eval.py >> logs/eval_build.log 2>&1 || exit 1
for e in saaras_fill ft_v2_nohint mini_ctc_base; do [ -e evalrun/outputs/$e ] || ln -s $HOME/oc/fable/sttft-v2-20261205/evalrun/outputs/$e evalrun/outputs/$e; done
cd evalrun
for E in v02_ctc v02_rnnt; do $LLMPY -B run_interp_v2.py $E --runs 3 --workers 6 >> ../logs/eval_interp_$E.log 2>&1 || exit 1; done
cd ..
python3 - <<PY
import json;t=0
for l in open("evalrun/spend.jsonl"): t+=json.loads(l)["inr"]
open("spend.jsonl","a").write(json.dumps({"t":"$(date +%FT%T)","inr":round(t),"what":"eval_llm_interpreter","note":"v02_ctc v02_rnnt x3 runs (evalrun/spend.jsonl total)"})+"\n")
PY
python3 -B scripts/score_v02.py --boot 1000 >> logs/eval_score.log 2>&1 || exit 1
$PY -B scripts/term_metrics_v02_tm2.py >> logs/term_metrics_v02_tm2.log 2>&1 || exit 1   # PRIMARY term report: tm2 matcher (termmetrics-v2-20261206)
$PY -B scripts/term_metrics_v02.py >> logs/term_metrics_v02.log 2>&1 || exit 1   # secondary: v1 matcher
cp out/results_v02.md out/results_v02_ft.md 2>/dev/null; ls out | tee -a $W/train_drive.log
