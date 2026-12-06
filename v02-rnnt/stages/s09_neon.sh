. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# D4: Neon window rewrites via Vertex batch (etasa, bucket prefix v02neon). Up to 4 rounds (failed windows are re-sent). Budget: labeller + Neon <= INR 25000; neon_batch.py sends the highest-value windows that fit (exit 75 = no room left; the rest keep Saaras text). The driver loop halts on actual label/neon spend > 25000.
pending(){ $PY - <<'PY'
import json,os
W=os.path.expanduser("~/oc/fable/sttft-v3-20261205/"); ok=set()
if os.path.exists(W+"data/neon_raw.jsonl"):
    for l in open(W+"data/neon_raw.jsonl"):
        o=json.loads(l)
        if o["ok"]: ok.add(o["wid"])
print(sum(1 for l in open(W+"data/windows.jsonl") if json.loads(l)["wid"] not in ok))
PY
}
for R in 1 2 3 4; do
  N=$(pending); log "neon round $R: $N windows without a Neon result"
  [ "$N" -eq 0 ] && break
  [ $R -gt 1 ] && [ "$N" -lt 5 ] && break
  $PY -B scripts/neon_batch.py mk >> logs/neon_batch.log 2>&1; rc=$?
  [ $rc -eq 75 ] && { log "NEON BUDGET: INR 25000 cap (labeller + Neon) has no room; remaining windows keep the Saaras text"; break; }
  [ $rc -ne 0 ] && exit $rc
  $PY -B scripts/neon_batch.py upload >> logs/neon_batch.log 2>&1 || exit 1
  $PY -B scripts/neon_batch.py submit >> logs/neon_batch.log 2>&1 || exit 1
  while true; do stopq75; sleep 180
    S=$($PY -B scripts/neon_batch.py poll 2>&1 | tail -1); echo "$(date +%T) $S" >> logs/neon_batch.log
    case "$S" in *SUCCEEDED*) break;; *FAILED*|*CANCELLED*|*EXPIRED*) log "neon batch $S"; exit 1;; esac
  done
  $PY -B scripts/neon_batch.py collect >> logs/neon_batch.log 2>&1 || exit 1
  python3 - <<PY
import json
J=json.load(open("$W/data/neon_jobs.json")); k=sorted(J,key=lambda x:int(x.split("_")[1]))[-1]; t=0.0
for l in open("$W/data/neon_spend.jsonl"):
    o=json.loads(l)
    if o["job"]==k: t+=o["inr"]
import subprocess; subprocess.run(["bash","-c","cd $W; . stages/env.sh; spend %.2f neon_gemini 'job %s (batch price basis UNVERIFIED = 50%% of list)'"%(t,k)])
print("neon spend",k,round(t,1))
PY
done
log "neon done: $(pending) windows still without a Neon result (they keep the Saaras text)"
