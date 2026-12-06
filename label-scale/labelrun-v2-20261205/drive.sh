#!/bin/bash
# drive.sh - resumable driver. launch: setsid nohup ./drive.sh >/dev/null 2>&1 &
# waits for prep, runs sets o2..o12 (max 3 sets live), then label + pilot gate + split + report. Safe to re-launch.
OUT=$HOME/oc/fable/labelrun-v2-20261205; cd "$OUT" || exit 1
LOG=$OUT/drive.log; NSETS=12; MAXLIVE=3
log(){ echo "$(date +%FT%T) $*" >> "$LOG"; }
py(){ python3 -B "$@"; }
live(){ pgrep -f "^python3 -B runset.py o?[a-z0-9]+$" | wc -l; }
spent(){ py -c "import sys;sys.path.insert(0,'$OUT');from common import *;print(round(spent_inr()))"; }
done_set(){ grep -q "SET DONE" "$OUT/runset_$1.log" 2>/dev/null; }
capped(){ grep -q "cap guard stop" "$OUT/runset_$1.log" 2>/dev/null; }
gate(){  # returns 0 if pilot gate passed
  py pipeline.py label pilot >> "$LOG" 2>&1
  py pipeline.py pilot >> "$LOG" 2>&1
  py -c "import json,sys;sys.exit(0 if json.load(open('$OUT/pilot.json'))['gate'] else 1)"
}
fail_gate(){ log "GATE_FAILED pilot precision below 97% (see pilot.json); stopping before labelling the full set"; echo GATE_FAILED > "$OUT/GATE_FAILED"; exit 2; }
log "drive.sh start pid $$ spend INR $(spent)"
# 1. wait for prep, relaunch workers (resumable) if ids are missing
for round in 1 2 3; do
  while pgrep -f prep_new.py >/dev/null; do sleep 120; done
  miss=$(py -c "
import json,glob
ids={json.loads(l)['id'] for f in glob.glob('$OUT/items_new_w*.jsonl') for l in open(f)}
print(sum(1 for e in json.load(open('$OUT/plan.json')) if e['id'] not in ids))")
  log "prep round $round finished; plan ids not prepped: $miss"
  [ "$miss" = "0" ] && break
  for w in 0 1 2 3 4 5; do setsid nohup nice -n 5 python3 -B prep_new.py $w 6 >> prep_w$w.log 2>&1 & done
  sleep 30
done
# 2. launch sets o2..oN, max MAXLIVE live; check the pilot gate as soon as the pilot set is done
GATE_CHECKED=0
for K in $(seq 1 $NSETS); do
  S=o$K
  if done_set $S; then log "$S already done"; continue; fi
  if [ $K -ne 1 ] || ! pgrep -af "runset.py o1" >/dev/null; then :; fi
  while [ "$(live)" -ge $MAXLIVE ] && ! pgrep -af "runset.py $S" >/dev/null; do
    if [ $GATE_CHECKED = 0 ] && done_set pilot; then gate && { GATE_CHECKED=1; log "pilot gate PASSED"; } || fail_gate; fi
    sleep 180
  done
  if pgrep -af "runset.py $S" >/dev/null; then log "$S already running"; continue; fi
  if [ $GATE_CHECKED = 0 ] && done_set pilot; then gate && { GATE_CHECKED=1; log "pilot gate PASSED"; } || fail_gate; fi
  if capped o$((K-1)) ; then log "cap guard stop seen in o$((K-1)); not launching $S"; break; fi
  py mkset.py $K 200 >> "$LOG" 2>&1
  setsid nohup python3 -B runset.py $S > runset_$S.log 2>&1 &
  log "launched runset $S (live now $(live)) spend INR $(spent)"
  sleep 60
done
# 3. wait for all runsets; resume any that died without SET DONE and without cap stop (max 2 passes)
for pass in 1 2 3; do
  while [ "$(live)" -gt 0 ]; do
    if [ $GATE_CHECKED = 0 ] && done_set pilot; then gate && { GATE_CHECKED=1; log "pilot gate PASSED"; } || fail_gate; fi
    sleep 180
  done
  again=0
  for S in pilot prod $(seq -f "o%g" 1 $NSETS); do
    [ -f items_$S.json ] || continue
    if ! done_set $S && ! capped $S; then log "resuming $S (pass $pass)"; setsid nohup python3 -B runset.py $S >> runset_$S.log 2>&1 & again=1; fi
  done
  [ $again = 0 ] && break
  sleep 30
done
# 4. label, gate, split, report
log "all sets collected or stopped; spend INR $(spent)"
py pipeline.py label pilot >> "$LOG" 2>&1; py pipeline.py pilot >> "$LOG" 2>&1
py -c "import json,sys;sys.exit(0 if json.load(open('$OUT/pilot.json'))['gate'] else 1)" || fail_gate
SETS=pilot,prod; for K in $(seq 1 $NSETS); do [ -f items_o$K.json ] && SETS=$SETS,o$K; done
py pipeline.py label $SETS >> "$LOG" 2>&1
py pipeline.py split >> "$LOG" 2>&1
py report.py > /dev/null 2>> "$LOG"
log "DRIVE COMPLETE sets=$SETS spend INR $(spent)"
