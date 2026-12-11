"""Measure the Mini endpoint configs on the torture sets (runs ON the Mini; audio never leaves Vinay's machines except
Saaras-routed windows, which go to Sarvam via Even's gateway inside the server).
Writes allres-style jsonl (same schema the torture scorer reads): OUT/<model>/<set>__clean.jsonl
  passes: rd-mini-legacy (config=legacy), rd-w1-v06only (config=w1 route=0 vad=0, reports speech_s), rd-w1 (config=w1, full)
usage: w1_measure.py --data DATA --ext EXT --halluc-dir H --out OUT [--sets halluc,tts,dec] [--passes ...] [--limit N]"""
import argparse, io, json, os, sys, time, collections, bisect
import numpy as np, soundfile as sf, requests
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--ext", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--sets", default="halluc,tts,dec"); ap.add_argument("--passes", default="rd-mini-legacy,rd-w1-v06only,rd-w1")
ap.add_argument("--url", default="http://vinays-mac-mini.taild457f9.ts.net:8090/v1/audio/transcriptions"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import prep
SR = 16000
PASS = {"rd-mini-legacy": {"config": "legacy"}, "rd-w1-v06only": {"config": "w1", "route": "0", "vad": "0"}, "rd-w1": {"config": "w1"}}

def sets():
    S = {}
    want = a.sets.split(",")
    if "halluc" in want: S.update(prep.build_sets(a.ext, a.data + "/tts", {}, "/tmp/none", want=("halluc",))[0])
    if "tts" in want: S["tts"] = prep.build_sets(a.ext, a.data + "/tts", {}, "/tmp/none", want=("tts",))[0]["tts"]
    if "dec" in want:
        D = a.data + "/dec"; rows = [json.loads(l) for l in open(D + "/eval_v06.jsonl")]
        touched = {l.strip() for l in open(D + "/touched.txt") if l.strip()}; c1u = {l.strip() for l in open(D + "/c1_uids89.txt") if l.strip()}
        dec = []
        for r in rows:
            if r["consult_uid"] in touched or r["consult_uid"] not in c1u: continue
            for w in r["windows"]:
                if w["dur"] < 0.5: continue
                dec.append(dict(id=w["wid"], path=D + "/" + w["audio"], meta={"consult_uid": r["consult_uid"]}))
        S["dec"] = dec
    if a.limit:
        for k in S: S[k] = S[k][:a.limit]
    return S

def post(x, fields):
    b = io.BytesIO(); sf.write(b, x, SR, format="WAV", subtype="PCM_16")
    for k in range(3):
        try:
            r = requests.post(a.url, files={"file": ("a.wav", b.getvalue(), "audio/wav")}, data={"response_format": "verbose_json", **fields}, timeout=900)
            if r.status_code == 200: return r.json()
        except requests.RequestException: pass
        time.sleep(5)
    return None

S = sets(); print({k: len(v) for k, v in S.items()}, flush=True)
for pname in a.passes.split(","):
    for sn, items in S.items():
        p = f"{a.out}/{pname}/{sn}__clean.jsonl"; os.makedirs(os.path.dirname(p), exist_ok=True)
        done = set()
        if os.path.exists(p):
            for l in open(p):
                try: done.add(json.loads(l)["id"])
                except Exception: pass
        t0 = time.time(); n = 0
        with open(p, "a") as f:
            for it in items:
                if it["id"] in done: continue
                x = it["audio"] if "audio" in it else prep.load(it["path"])
                d = post(x, PASS[pname])
                if d is None: f.write(json.dumps({"id": it["id"], "skipped": True, "err": "http"}) + "\n"); continue
                segs = d["segments"]
                fin_v06 = [s for s in segs if s.get("engine") == "v0.6"]
                rec = {"id": it["id"], "text": d["text"], "raw": " ".join((s.get("raw") or s.get("text") or "") if s.get("engine") == "v0.6" else (s.get("text") or "") for s in segs).strip(),
                       "cap": any(s.get("hit_token_cap") for s in fin_v06), "rtf": d["timing"]["rtf"], "dur": d["duration"],
                       "segs": [{k: s.get(k) for k in ("engine", "lang", "speech_s", "tokens_generated", "hit_token_cap", "loop", "route_reason", "route_error", "start", "end")} for s in segs]}
                if pname == "rd-w1-v06only": rec["v06_text_by_seg"] = [s.get("text") for s in segs]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush(); n += 1
        open(p + ".done", "w").write(json.dumps({"wall_s": round(time.time() - t0, 1), "n_new": n}))
        print(pname, sn, "done", n, round(time.time() - t0), "s", flush=True)
print("MEASURE_DONE", flush=True)
