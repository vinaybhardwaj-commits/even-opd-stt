"""Teleconsult ingest daemon (box). Reads tc/downloaded.jsonl (rows {id, title, size}) written by the Drive download cells.
For each new mp4: ffmpeg -> 16 kHz mono; energy-based pause finder; cut into chunks of 60-180 s at the longest pause (target 150 s);
drop chunks with < 8 s of voiced frames; write tc/chunks/<cid>/<cid>_<k>.flac (0600) + rows to tc/chunks.jsonl; delete the mp4.
Every ~10 consults, stage new chunk dirs to the private Modal volume grokbot-round-e-data:/tc/chunks/ and mark them uploaded.
Meet code + start time parsed from the Drive title, e.g. 'tti-aoig-vjv (2026-12-11 23:13 GMT+5:30)'."""
import json, os, re, subprocess, time, shutil, glob
import numpy as np, soundfile as sf
B = "/workspace/round-e/tc"; SR = 16000
os.makedirs(B + "/chunks", exist_ok=True); os.makedirs(B + "/stage", exist_ok=True)
DL, MAN, DONE, UP = B + "/downloaded.jsonl", B + "/chunks.jsonl", B + "/ingested.txt", B + "/uploaded.txt"
def rd(p): return [l.strip() for l in open(p)] if os.path.exists(p) else []
def decode(p):
    b = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, timeout=900, check=True).stdout
    return np.frombuffer(b, dtype=np.int16).astype(np.float32) / 32768.0
def chunks(x, lo=60.0, hi=180.0, tgt=150.0):
    f = int(0.05 * SR); n = len(x) // f
    e = np.sqrt((x[: n * f].reshape(n, f) ** 2).mean(1) + 1e-10); db = 20 * np.log10(e)
    thr = max(np.percentile(db, 20) + 6, -50.0); voiced = db > thr
    out, s = [], 0
    while n - s > hi / 0.05:
        a, b = s + int(lo / 0.05), s + int(hi / 0.05)
        # longest run of unvoiced frames inside [a, b), prefer near target
        best, bi, run = -1, a + int((tgt - lo) / 0.05), 0
        for i in range(a, b):
            run = run + 1 if not voiced[i] else 0
            score = run - abs(i - (s + tgt / 0.05)) * 0.002
            if run >= 4 and score > best: best, bi = score, i - run // 2
        out.append((s, bi)); s = bi
    out.append((s, n))
    return [(a * f, b * f, float(voiced[a:b].sum()) * 0.05) for a, b in out]
def upload():
    st = [d for d in os.listdir(B + "/stage")]
    if not st: return
    r = subprocess.run(["modal", "volume", "put", "--force", "grokbot-round-e-data", B + "/stage", "/tc/chunks"], capture_output=True, text=True, timeout=3600)
    if r.returncode == 0:
        with open(UP, "a") as fo:
            for d in st: fo.write(d + "\n"); shutil.rmtree(B + "/stage/" + d)
    else: print("upload fail", r.stderr[-300:], flush=True)
TT = re.compile(r"^([a-z]{3,4}-[a-z]{4}-[a-z]{3})\s*\((\d{4}-\d\d-\d\d) (\d\d:\d\d)")
pend = 0
while True:
    done = set(rd(DONE)); new = 0
    for l in rd(DL):
        try: d = json.loads(l)
        except Exception: continue
        cid = d["id"]; mp4 = f"{B}/mp4/{cid}.mp4"
        if cid in done or not os.path.exists(mp4): continue
        m = TT.match(d.get("title", "")); meet, date, hm = (m.group(1), m.group(2), m.group(3)) if m else ("", "", "")
        try: x = decode(mp4)
        except Exception as ex:
            print("decode fail", cid, str(ex)[:100], flush=True); x = None
        rows = []
        if x is not None and len(x) > SR * 5:
            od = f"{B}/stage/{cid}"; os.makedirs(od, exist_ok=True)
            for k, (a, b, v) in enumerate(chunks(x)):
                if v < 8.0: continue
                p = f"{od}/{cid}_{k:03d}.flac"; sf.write(p, x[a:b], SR, format="FLAC"); os.chmod(p, 0o600)
                rows.append({"id": f"{cid}_{k:03d}", "cid": cid, "meet": meet, "date": date, "time": hm, "k": k, "start_s": round(a / SR, 2), "dur": round((b - a) / SR, 2), "voiced_s": round(v, 1),
                             "wav": f"/workspace/round-e/tc/chunks/{cid}/{cid}_{k:03d}.flac", "vol": f"/tc/chunks/{cid}/{cid}_{k:03d}.flac"})
            # keep a box copy for the API members (box-side Gemini); hardlink-free copy, removed after labelling
            os.makedirs(f"{B}/chunks/{cid}", exist_ok=True)
            for r_ in rows: shutil.copy(r_["wav"].replace("/chunks/", "/stage/"), r_["wav"])
        with open(MAN, "a") as fo:
            for r_ in rows: fo.write(json.dumps(r_) + "\n")
        with open(DONE, "a") as fo: fo.write(cid + "\n")
        if x is not None and len(x) > SR * 5:
            with open(B + "/staged.txt", "a") as fo: fo.write(cid + "\n")
        os.remove(mp4); new += 1
    if new == 0: time.sleep(20)
