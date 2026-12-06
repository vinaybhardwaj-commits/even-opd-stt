. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# D4: label the newly added consults. va = category A (labelrun-v2 windows already in GCS), vn = categories B/C (windows prepped now). Hard cap INR 15000 inside labeler/common.py.
L=$W/labeler; cd $L
NPLAN=$(python3 -c "import json;print(len(json.load(open('plan_new.json'))))")
# 1. window prep for vn (VAD + mp3 + upload to gs://clinical-infra-eta-labels/audio_v02/), 4 shards, resumable
PIDS=""
if ! done_ labprep; then
  for k in 0 1 2 3; do ( nice -n 8 python3 -B prep_new.py $k 4 >> $W/logs/labprep_$k.log 2>&1 ) & PIDS="$PIDS $!"; done
fi
# 2. labelling of va in parallel with the prep
( nice -n 5 python3 -B runset.py va >> $W/logs/runset_va.log 2>&1 ) & PVA=$!
[ -n "$PIDS" ] && wait $PIDS
python3 - <<PY
import json,glob
seen={}
for f in sorted(glob.glob("items_new_w*.jsonl")):
    for l in open(f):
        o=json.loads(l); seen[o["id"]]=o
items=list(seen.values()); json.dump({"set":"vn","items":items},open("items_vn.json","w"))
print("items_vn",len(items),"of plan $NPLAN; with windows",sum(1 for i in items if i["windows"]))
PY
mark labprep
log "labprep done; waiting for runset va (pid $PVA)"
wait $PVA
grep -q "SET DONE va" $W/logs/runset_va.log && log "runset va finished" || log "WARNING runset va ended without SET DONE (cap guard or failure); see logs/runset_va.log"
nice -n 5 python3 -B runset.py vn >> $W/logs/runset_vn.log 2>&1
grep -q "SET DONE vn" $W/logs/runset_vn.log && log "runset vn finished" || log "WARNING runset vn ended without SET DONE (cap guard or failure); see logs/runset_vn.log"
python3 - <<PY
import json
t=0.0
for l in open("spend.jsonl"): t+=json.loads(l).get("inr",0)
import subprocess
subprocess.run(["bash","-c","cd $W; . stages/env.sh; spend %.2f label_gemini 'labeler/spend.jsonl total (batch price basis UNVERIFIED = 50%% of list)'"%t])
print("labeler spend INR %.1f"%t)
PY
exit 0
