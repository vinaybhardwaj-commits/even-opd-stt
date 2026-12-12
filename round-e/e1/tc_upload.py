"""Uploader daemon: moves fully-staged consult dirs (tc/staged.txt) into tc/upbatch and puts them on grokbot-round-e-data:/tc/chunks."""
import os, shutil, subprocess, time
B = "/workspace/round-e/tc"; os.makedirs(B + "/upbatch", exist_ok=True)
def rd(p): return [l.strip() for l in open(p)] if os.path.exists(p) else []
while True:
    up = set(rd(B + "/uploaded.txt"))
    for c in rd(B + "/staged.txt"):
        if c not in up and os.path.isdir(f"{B}/stage/{c}"): shutil.move(f"{B}/stage/{c}", f"{B}/upbatch/{c}")
    batch = os.listdir(B + "/upbatch")
    if not batch: time.sleep(30); continue
    r = subprocess.run(["modal", "volume", "put", "--force", "grokbot-round-e-data", B + "/upbatch", "/tc/chunks"], capture_output=True, text=True, timeout=7200)
    if r.returncode == 0:
        with open(B + "/uploaded.txt", "a") as fo:
            for c in batch: fo.write(c + "\n"); shutil.rmtree(f"{B}/upbatch/{c}")
        print(time.strftime("%H:%M"), "uploaded", len(batch), flush=True)
    else: print("put fail", r.stderr[-300:], flush=True); time.sleep(60)
