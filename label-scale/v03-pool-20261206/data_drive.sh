#!/bin/bash
# v0.3 pool data stages (resumable, state/dN.done). Waits for state/label.done. Never touches sttft-v3 / sttft-v2 / heldout-labels / pool dirs.
W=$HOME/oc/fable/v03-pool-20261206; cd $W; export V3_W=$W/ PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
. $HOME/oc/fable/gcp_env.sh
PY=$W/venv/bin/python
log(){ echo "$(date +%FT%T) $*" | tee -a $W/logs/data_drive.log; }
done_(){ [ -f $W/state/$1.done ]; }; mark(){ touch $W/state/$1.done; log "STAGE OK $1"; }
while [ ! -f state/label.done ]; do [ -f state/GATE_STOP ] && { log "label gate stop, exiting"; exit 75; }; sleep 60; done
log "data driver start (labels done)"
run(){ s=$1; shift; done_ $s && return 0; log "STAGE START $s"; "$@" >> logs/stage_$s.log 2>&1 || { log "STAGE FAILED $s (see logs/stage_$s.log)"; touch state/FAILED_$s; exit 1; }; mark $s; }
d1(){ python3 -B scripts/pool_labels_merge.py vp; }
d2(){ $PY -B scripts/prep_index_v3.py && cat data/index_report.json; }
d3(){ $PY -B scripts/build_windows.py && python3 - <<'PY'
import json,os
W=os.path.expanduser("~/oc/fable/v03-pool-20261206/"); ws=[json.loads(l) for l in open(W+"data/windows.jsonl")]
os.makedirs(W+"out",exist_ok=True)
with open(W+"out/neon_todo_windows.tsv","w") as f:
    f.write("wid\tuid\tsplit\tlang\tt0\tt1\tdur_s\tkinds\n")
    for w in ws: f.write("%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n"%(w["wid"],w["uid"],w["split"],w["lang"],w["t0"],w["t1"],w["dur"],",".join(w["kinds"])))
open(W+"data/neon_todo.txt","w").write("\n".join(w["wid"] for w in ws)+"\n")
import collections
print("neon todo windows",len(ws),"hours %.2f"%(sum(w["dur"] for w in ws)/3600),dict(collections.Counter(w["lang"] for w in ws)))
PY
}
d4(){ $PY -B scripts/merge_windows.py words && $PY -B scripts/v3_x3_list.py && cat data/mw_words.txt <(echo) data/xw_hint_words.txt | sort -u > data/xw_all.txt && python3 -B scripts/xlit_words.py data/xw_all.txt && python3 -B scripts/v3_x3_list.py && python3 -B scripts/xlit3_words.py data/x3_need.jsonl && $PY -B scripts/merge_windows.py && cat data/merge_report.json; }
d5(){ for k in 0 1 2; do grep -q LONG_SPLIT_SHARD_DONE logs/long_split_$k.out || { echo "long split shard $k not done"; return 1; }; done; $PY -B scripts/v3_long_split.py merge && nice -n 5 $PY -B scripts/prepare_data.py && $PY -B scripts/v3_hours.py; }
d6(){ for k in 0 1 2; do ( nice -n 8 $PY -B scripts/cut_audio.py $k 3 >> logs/cut_audio_run_$k.log 2>&1 ) & done; wait; for k in 0 1 2; do grep -q CUT_DONE logs/cut_audio_$k.log || { echo "cut_audio $k not done"; return 1; }; done; }
run d1 d1; run d2 d2; run d3 d3; run d4 d4; run d5 d5; run d6 d6
log "DATA DONE"; touch state/data.done
