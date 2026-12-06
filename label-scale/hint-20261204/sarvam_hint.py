"""Arm E: Saaras v4 codemix batch job with `keyterms` (patient's Rx tokens, or other-patient control). E0 = same job, no keyterms, same mp3 (apples-to-apples baseline for the audio file used here).
Reuses sarvam_lane.Gateway + job_params read-only (no bytecode). Spend ledger spend.jsonl; hard cap CAP_INR across all arms. Usage: sarvam_hint.py ARM [uid ...]  ARM in E0|E_true|E_ctl"""
import sys, os, json, time, threading
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/dev/eta-lab-run/kit"))
from reb import sarvam_lane as sl
from concurrent.futures import ThreadPoolExecutor
WORK = os.path.expanduser("~/oc/fable/hint-20261204"); CAP_INR = 800.0; RATE = 0.49 / 60.0       # list rate, >=30 s billed per job (same basis as the baseline run)
cost = lambda d: max(d, 30.0) * RATE
arm = sys.argv[1]; only = set(sys.argv[2:])
cons = json.load(open(WORK + "/consults.json")); lock = threading.Lock(); LEDGER = WORK + "/spend.jsonl"
def spent_total():
    if not os.path.exists(LEDGER): return 0.0
    return sum(json.loads(l)["inr"] for l in open(LEDGER) if l.strip())
state = {"spent": spent_total(), "ok": 0, "fail": 0}
os.makedirs(f"{WORK}/sarvam/{arm}", exist_ok=True); gw = sl.Gateway()
def work(c):
    u = c["uid"]; dst = f"{WORK}/sarvam/{arm}/{u}.json"
    if os.path.exists(dst) or (only and u not in only): return
    need = cost(c["dur_s"])
    with lock:
        if state["spent"] + need > CAP_INR: print("cap reached, skip", u, flush=True); return
        state["spent"] += need                                  # reserve; failed jobs are NOT refunded (they may still bill)
        open(LEDGER, "a").write(json.dumps({"arm": arm, "uid": u, "inr": round(need, 3), "t": time.time()}) + "\n")
    params = sl.job_params("codemix")
    if arm != "E0":
        kt = [t for t in (c["hint_true"] if arm == "E_true" else c["hint_ctl"])][:50]
        params = {**params, "keyterms": kt}
    try:
        raw, meta = gw.transcribe(c["clip"], params)
        res, ents = sl._entries(raw)
        segs = [{"t0_s": float(e.get("start", e.get("start_time_seconds", 0))), "t1_s": float(e.get("end", e.get("end_time_seconds", 0))), "text": e.get("transcript") or ""} for e in ents]
        doc = {"arm": arm, "uid": u, "segments": segs, "text": res.get("transcript") or " ".join(s["text"] for s in segs), "job_id": meta.get("job_id"), "n_keyterms": len(params.get("keyterms", [])), "audio_s": c["dur_s"]}
        json.dump(doc, open(dst + ".tmp", "w"), ensure_ascii=False); os.replace(dst + ".tmp", dst)
        with lock: state["ok"] += 1
        print("ok", u, len(segs), flush=True)
    except Exception as e:
        with lock: state["fail"] += 1
        print("FAIL", u, str(e)[:160], flush=True)
with ThreadPoolExecutor(3) as ex: list(ex.map(work, cons))
print("done", arm, state, flush=True)
