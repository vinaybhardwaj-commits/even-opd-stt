"""Snapshot /rd/work/<run>/last at every eval step (multiples of 500) to /rd/work/<run>/ckpt_<step> for mid-run dev evals and
checkpoint averaging (the trainer itself keeps only best/ and last/). CPU-only poller, exits on TRAIN_DONE.
usage: modal run --detach train/snap_modal.py --run D-a"""
import modal, os, json, time, shutil
app = modal.App("grokbot-round-d-snap"); rd = modal.Volume.from_name("grokbot-round-d")
@app.function(image=modal.Image.debian_slim(python_version="3.11"), cpu=1, memory=2048, timeout=6 * 3600, volumes={"/rd": rd})
def poll(run: str, every: int = 500):
    W = f"/rd/work/{run}"; got = set()
    while True:
        try: rd.reload()
        except Exception: pass
        p = W + "/last/state.json"
        if os.path.exists(p):
            try:
                s = json.load(open(p))["step"]
                d = f"{W}/ckpt_{s}"
                if s % every == 0 and s not in got and not os.path.exists(d):
                    shutil.copytree(W + "/last", d + "_tmp"); os.rename(d + "_tmp", d); rd.commit(); print("snap", s, flush=True)
                got.add(s)
            except Exception as e: print("err", type(e).__name__, e, flush=True)
        if os.path.exists(W + "/TRAIN_DONE"): return sorted(x for x in got if x % every == 0)
        time.sleep(30)
@app.local_entrypoint()
def main(run: str): print(poll.remote(run))
