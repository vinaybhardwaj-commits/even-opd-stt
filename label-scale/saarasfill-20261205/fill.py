"""Saaras v4 gap fill. mode=transcribe. Held-out first, then train. Writes tx/<uid>.json (reb.track.v1 stt track, same schema as existing tracks),
manifest.tsv (append-only; latest row per uid wins), spend.jsonl. Never writes into reb track stores. Run: ~/.venv-sarvam/bin/python -B fill.py"""
import sys, os, json, time, csv, glob, subprocess, threading, shutil, datetime, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/dev/eta-lab-run/kit"))
from reb import sarvam_lane as sl
from concurrent.futures import ThreadPoolExecutor
W = os.path.expanduser("~/oc/fable/saarasfill-20261205"); TX = W + "/tx"; TMP = W + "/tmp"
CAP_INR = 15000.0; RATE = 0.49 / 60.0; WORKERS = 4; MODE = "transcribe"
cost = lambda d: max(d, 30.0) * RATE
CLIPS = os.path.expanduser("~/eta-data/consult/clips")
MAN = W + "/manifest.tsv"; LEDGER = W + "/spend.jsonl"; lock = threading.Lock()
if not os.path.exists(MAN): open(MAN, "w").write("consult_uid\tset\taudio_min\tmode\tjob_id\tstatus\n")
def latest_status():
    d = {}
    for r in csv.DictReader(open(MAN), delimiter="\t"): d[r["consult_uid"]] = r["status"]
    return d
def has_saaras(uid):
    for f in glob.glob(os.path.expanduser(f"~/eta-data/reb/*/*/_consults/{uid}/tracks/stt.sarvam-saaras-v4__*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        if d.get("status") == "ok" and sum(len((s.get("text") or "").split()) for s in d.get("segments") or []) > 0: return True
    return False
rows = sl.latest_rows()
ho = list(csv.DictReader(open(os.path.expanduser("~/oc/fable/nextevent-v2-20261205/heldout600.tsv")), delimiter="\t"))
hoset = {r["consult_uid"] for r in ho}
plan = json.load(open(os.path.expanduser("~/oc/fable/labelrun-v2-20261205/plan.json")))
todo = []
for r in ho:
    if not has_saaras(r["consult_uid"]): todo.append((r["consult_uid"], "heldout", float(r["minutes"])))
for p in plan:
    if p["source"] == "old_eta" and p["consult_uid"] not in hoset and not has_saaras(p["consult_uid"]): todo.append((p["consult_uid"], "train", float(p["minutes"])))
done = latest_status()
if len(sys.argv) > 1 and sys.argv[1] == "list":
    c = collections.Counter(s for _, s, _ in todo); print(c, sum(m for *_, m in todo) / 60); sys.exit()
state = {"spent": sum(json.loads(l)["inr"] for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0, "ok": 0, "fail": 0}
gw = sl.Gateway()
def log(uid, st, sset, mn, jid=""):
    with lock: open(MAN, "a").write(f"{uid}\t{sset}\t{mn:.2f}\t{MODE}\t{jid}\t{st}\n")
def work(t):
    uid, sset, mn = t
    if done.get(uid) in ("ok", "too_long", "no_clip_row") or os.path.exists(f"{TX}/{uid}.json"): return
    row = rows.get(uid)
    if not row or row.get("status") != "cut": log(uid, "no_clip_row", sset, mn); return
    if mn * 60 > 7000:
        log(uid, "too_long", sset, mn); return
    need = cost(mn * 60)
    with lock:
        if state["spent"] + need > CAP_INR: print("cap reached, skip", uid, flush=True); return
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
        if dur > 7000:
            log(uid, "too_long", sset, dur / 60); return
        params = sl.job_params(MODE)
        raw, meta = gw.transcribe(path, params)
        clip = {"path": path, "bytes": os.path.getsize(path), "span_start_ms": sl._ist_ms(row["span_start"]), "span_end_ms": sl._ist_ms(row["span_end"])}
        t = sl.build_tracks(row, clip, params, raw, meta, datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), layers=("stt",))["stt"]
        t["extras"]["fill"] = "saarasfill-20261205"; t["extras"]["audio_s"] = round(dur, 3)
        json.dump(t, open(f"{TX}/{uid}.json.tmp", "w"), ensure_ascii=False); os.replace(f"{TX}/{uid}.json.tmp", f"{TX}/{uid}.json")
        log(uid, t["status"] if t["status"] == "ok" else "empty", sset, dur / 60, meta.get("job_id"))
        with lock: state["ok"] += 1
        print("ok", uid, sset, len(t["segments"]), flush=True)
    except Exception as e:
        with lock: state["fail"] += 1
        log(uid, "failed", sset, mn); print("FAIL", uid, str(e)[:160], flush=True)
    finally:
        if tmpd: shutil.rmtree(tmpd, ignore_errors=True)
with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(work, todo))
print("done", state, flush=True)
