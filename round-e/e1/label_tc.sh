#!/bin/bash
# E1 teleconsult labelling loop, API members (box side): g38f + gt1 on every new chunk batch. GPU members + gated Opus run in later stages.
cd /workspace/round-e && source env.sh
mkdir -p tc/lab
while true; do
  python3 spend_e1.py >/dev/null 2>&1; rc=$?
  if [ $rc -eq 3 ]; then echo "$(date +%H:%M) spend >=95% cap, stopping"; exit 0; fi
  python3 - <<'PY'
import json, os
rows=[json.loads(l) for l in open("tc/chunks.jsonl")]
done=set()
for m in ("g38f","gt1"):
    f=f"tc/lab/tc_{m}.jsonl"
    s={json.loads(l)["id"] for l in open(f)} if os.path.exists(f) else set()
    done = s if not done else done & s
todo=[r for r in rows if r["id"] not in done and os.path.exists(r["wav"])]
open("tc/lab/todo.jsonl","w").writelines(json.dumps(r)+"\n" for r in todo[:400])
print(len(todo))
PY
  n=$(wc -l < tc/lab/todo.jsonl)
  if [ "$n" -eq 0 ]; then sleep 60; continue; fi
  $PY repo/round-e/panel/members.py g38f --items tc/lab/todo.jsonl --out tc/lab/tc_g38f.jsonl --cap-usd 600 &
  $PY repo/round-e/panel/members.py gt1 --items tc/lab/todo.jsonl --out tc/lab/tc_gt1.jsonl --cap-usd 600 &
  wait
  echo "$(date +%H:%M) batch $n done"
done
