"""Reconcile + next download batch. Adds any tc/mp4 file not yet in downloaded.jsonl, appends last batch ids to attempted.txt,
drops downloaded/attempted ids from order_p.jsonl, prints the next N rows. usage: tc_next.py N"""
import json, os, sys
os.chdir("/workspace/round-e/tc")
o = {json.loads(l)["id"]: json.loads(l) for l in open("order.jsonl")}
d = {json.loads(l)["id"] for l in open("downloaded.jsonl") if l.strip()}
add = [f[:-4] for f in os.listdir("mp4") if f.endswith(".mp4") and f[:-4] not in d and f[:-4] in o]
with open("downloaded.jsonl", "a") as fo:
    for i in add: fo.write(json.dumps({"id": i, "title": o[i]["title"], "size": o[i]["size"]}) + "\n"); os.chmod("mp4/" + i + ".mp4", 0o600)
d |= set(add)
if os.path.exists("batch.txt"):
    with open("attempted.txt", "a") as fo: fo.write(open("batch.txt").read())
att = set(open("attempted.txt").read().split()) if os.path.exists("attempted.txt") else set()
P = [l for l in open("order_p.jsonl") if json.loads(l)["id"] not in d and json.loads(l)["id"] not in att]
open("order_p.jsonl", "w").writelines(P)
n = int(sys.argv[1]); nxt = P[:n]
open("batch.txt", "w").write("".join(json.loads(l)["id"] + "\n" for l in nxt))
sys.stderr.write(f"reconciled {len(add)}; left {len(P)}; mp4 backlog {len(os.listdir('mp4'))}\n")
print("".join(nxt), end="")
