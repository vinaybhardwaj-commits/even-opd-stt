"""Saaras v4 pool fill (saarasv4-pool-20261205). mode=transcribe, same path/format as saarasfill-20261205/fill.py.
Targets: targets_clean.tsv first, then targets_unknown.tsv (flagged set=unknown). Resumable: manifest.tsv append-only (latest row per uid wins), tx/<uid>.json atomic.
Run: nice -n 10 ~/.venv-sarvam/bin/python -B pool.py   (optional arg: list)"""
import sys, os, json, time, csv, subprocess, threading, shutil, datetime, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/dev/eta-lab-run/kit"))
from reb import sarvam_lane as sl
from concurrent.futures import ThreadPoolExecutor
W = os.path.expanduser("~/oc/fable/saarasv4-pool-20261205"); TX = W + "/tx"; TMP = W + "/tmp"
os.makedirs(TX, exist_ok=True); os.makedirs(TMP, exist_ok=True)
CAP_INR = 25000.0; RATE = 0.49 / 60.0; WORKERS = 4; MODE = "transcribe"; TAG = "saarasv4-pool-20261205"; MAXFAIL_RUN = 25
cost = lambda d: max(d, 30.0) * RATE
CLIPS = os.path.expanduser("~/eta-data/consult/clips")
MAN = W + "/manifest.tsv"; LEDGER = W + "/spend.jsonl"; lock = threading.Lock()
if not os.path.exists(MAN): open(MAN, "w").write("consult_uid\tset\taudio_min\tmode\tjob_id\tstatus\n")
def tsv(p): return list(csv.DictReader(open(p, newline=""), delimiter="\t"))
def latest_status():
    d = {}
    for r in tsv(MAN): d[r["consult_uid"]] = r["status"]
    return d
F = os.path.expanduser("~/oc/fable/")
ho = tsv(F + "nextevent-v2-20261205/heldout600.tsv"); held_u = {r["consult_uid"] for r in ho}
held_p = {r["patient_key"] for r in ho}
for p in (F + "nextevent-v2-20261205/heldout_patients600.txt", F + "nextevent-20261205/heldout_patients.txt"):
    held_p |= {l.strip() for l in open(p) if l.strip()}
todo = []
for name, sset in (("targets_clean.tsv", "clean"), ("targets_unknown.tsv", "unknown")):
    for r in tsv(W + "/" + name):
        todo.append((r["consult_uid"], sset, float(r["audio_min"]), r["patient_keys"]))
# hard assertion: nothing held-out (uid or patient) is ever transcribed
assert not any(u in held_u for u, *_ in todo), "HELD-OUT UID IN TARGETS"
assert not any(set(pk.split(",")) & held_p for *_, pk in todo if pk), "HELD-OUT PATIENT IN TARGETS"
assert len({u for u, *_ in todo}) == len(todo), "duplicate targets"
rows = sl.latest_rows()
done = latest_status()
if len(sys.argv) > 1 and sys.argv[1] == "list":
    c = collections.Counter(s for _, s, *_ in todo); print(c, sum(m for _, _, m, _ in todo) / 60); sys.exit()
state = {"spent": sum(json.loads(l)["inr"] for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0, "ok": 0, "fail": 0, "consec_fail": 0, "stop": False}
gw = sl.Gateway()
def log(uid, st, sset, mn, jid=""):
    with lock: open(MAN, "a").write(f"{uid}\t{sset}\t{mn:.2f}\t{MODE}\t{jid}\t{st}\n")
def work(t):
    uid, sset, mn, _pk = t
    if state["stop"]: return
    if done.get(uid) in ("ok", "empty", "too_long", "no_clip_row") or os.path.exists(f"{TX}/{uid}.json"): return
    row = rows.get(uid)
    if not row or row.get("status") != "cut": log(uid, "no_clip_row", sset, mn); return
    if mn * 60 > 7000: log(uid, "too_long", sset, mn); return
    need = cost(mn * 60)
    with lock:
        if state["spent"] + need > CAP_INR: print("cap reached, skip", uid, flush=True); state["stop"] = True; return
        state["spent"] += need                                    # reserve; failed jobs are not refunded
        open(LEDGER, "a").write(json.dumps({"uid": uid, "set": sset, "inr": round(need, 3), "t": time.time()}) + "\n")
    local = f"{CLIPS}/{row['path']}/consult.flac"; tmpd = None; path = local
    try:
        if not os.path.exists(local):
            tmpd = f"{TMP}/{uid}"; os.makedirs(tmpd, exist_ok=True); path = tmpd + "/consult.flac"
            r = subprocess.run(["bash", "-c", f'source ~/oc/fable/stt17-20261202/r2audio.sh; rclone copyto "ea:eta-audio/consult-clips/{row["path"]}/consult.flac" "{path}" 2>&1 | tail -2'], capture_output=True, text=True)
            if not os.path.exists(path): raise RuntimeError("r2 download failed " + r.stdout[-150:])
        with open(path, "rb") as f:
            if f.read(4) != b"fLaC": raise RuntimeError("not flac")
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip() or 0)
        if dur > 7000: log(uid, "too_long", sset, dur / 60); return
        params = sl.job_params(MODE)
        raw, meta = gw.transcribe(path, params)
        clip = {"path": path, "bytes": os.path.getsize(path), "span_start_ms": sl._ist_ms(row["span_start"]), "span_end_ms": sl._ist_ms(row["span_end"])}
        t = sl.build_tracks(row, clip, params, raw, meta, datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), layers=("stt",))["stt"]
        t["extras"]["fill"] = TAG; t["extras"]["audio_s"] = round(dur, 3); t["extras"]["pool_set"] = sset
        json.dump(t, open(f"{TX}/{uid}.json.tmp", "w"), ensure_ascii=False); os.replace(f"{TX}/{uid}.json.tmp", f"{TX}/{uid}.json")
        log(uid, t["status"] if t["status"] == "ok" else "empty", sset, dur / 60, meta.get("job_id"))
        with lock: state["ok"] += 1; state["consec_fail"] = 0
        print("ok", uid, sset, len(t["segments"]), flush=True)
    except Exception as e:
        with lock:
            state["fail"] += 1; state["consec_fail"] += 1
            if state["consec_fail"] >= MAXFAIL_RUN: state["stop"] = True; print("STOP: consecutive failures", flush=True)
        log(uid, "failed", sset, mn); print("FAIL", uid, str(e)[:160], flush=True)
    finally:
        if tmpd: shutil.rmtree(tmpd, ignore_errors=True)
print("start", len(todo), "targets; spent so far", round(state["spent"], 2), flush=True)
with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(work, todo))
print("done", {k: v for k, v in state.items() if k != "stop"}, "stopped", state["stop"], flush=True)
