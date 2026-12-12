#!/bin/bash
# E1 teleconsult GPU members: parrot (Parrotlet-a 2.5 Pro, all langs; replaced omni 07:55 after the heldout gate) + indic (hi/kn/te) on uploaded chunks that already have g38f text (lang from its script).
cd /workspace/round-e && source env.sh
mkdir -p tc/gpu
while true; do
  python3 spend_e1.py >/dev/null 2>&1; [ $? -eq 3 ] && { echo "cap"; exit 0; }
  B=$(python3 - <<'PY'
import json, os, time, glob
def lang(t):
    c={"kn":0,"te":0,"hi":0,"lat":0}
    for ch in t:
        o=ord(ch)
        if 0x0C80<=o<=0x0CFF: c["kn"]+=1
        elif 0x0C00<=o<=0x0C7F: c["te"]+=1
        elif 0x0900<=o<=0x097F: c["hi"]+=1
        elif ch.isascii() and ch.isalpha(): c["lat"]+=1
    tot=sum(c.values()) or 1; best=max(("kn","te","hi"), key=lambda k:c[k])
    return best if c[best]/tot>0.15 else "en"
up=set(l.strip() for l in open("tc/uploaded.txt")) if os.path.exists("tc/uploaded.txt") else set()
g={json.loads(l)["id"]:json.loads(l).get("text") for l in open("tc/lab/tc_g38f.jsonl")} if os.path.exists("tc/lab/tc_g38f.jsonl") else {}
sent=set()
for f in glob.glob("tc/gpu/items_*.jsonl"): sent|={json.loads(l)["id"] for l in open(f)}
rows=[json.loads(l) for l in open("tc/chunks.jsonl")]
todo=[r for r in rows if r["cid"] in up and r["id"] in g and g[r["id"]] is not None and r["id"] not in sent]
if len(todo)<150 and not os.path.exists("tc/gpu/flush"): print(""); raise SystemExit
b=time.strftime("%m%d%H%M")
with open(f"tc/gpu/items_{b}.jsonl","w") as fo:
    for r in todo: fo.write(json.dumps({"id":r["id"],"wav":"/data"+r["vol"],"lang":lang(g[r["id"]] or ""),"dur":r["dur"]})+"\n")
print(b)
PY
)
  if [ -z "$B" ]; then sleep 120; continue; fi
  modal volume put --force grokbot-round-e tc/gpu/items_$B.jsonl /items/tc_$B.jsonl >/dev/null 2>&1
  while [ $(pgrep -fc "asr_modal.py --items items/tc_") -ge 3 ]; do sleep 30; done
  (cd repo/round-e && setsid nohup modal run panel/asr_modal.py --items items/tc_$B.jsonl --set tc_$B --members parrotb,indic --shards parrotb=2,indic=6 > /workspace/round-e/logs/gpu_tc_$B.log 2>&1 &)
  echo "$(date +%H:%M) gpu batch $B launched: $(wc -l < tc/gpu/items_$B.jsonl) chunks"; sleep 60
done
