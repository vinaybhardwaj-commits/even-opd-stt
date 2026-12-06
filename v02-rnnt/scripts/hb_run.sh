#!/bin/bash
# usage: hb_run.sh HBFILE CMD ARGS...   Runs CMD in the foreground sense (stdout/stderr pass through, rc returned) and appends a heartbeat line to HBFILE every HB_SEC (default 240) while CMD is alive.
# The heartbeat dies with CMD, so it proves the process is alive (not that it is making progress); it keeps the idle watchdog from stopping the VM during long silent steps (align, ONNX export).
hb=$1; hbn=$(basename $1); shift; mkdir -p "$(dirname $hb)"; "$@" & P=$!
while kill -0 $P 2>/dev/null; do
  for i in $(seq 1 ${HB_SEC:-240}); do kill -0 $P 2>/dev/null || break; sleep 1; done
  kill -0 $P 2>/dev/null && echo "$(date +%FT%T) hb $hbn pid $P alive" >> $hb
done
wait $P
