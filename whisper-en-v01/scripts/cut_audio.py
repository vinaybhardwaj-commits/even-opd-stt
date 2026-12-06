#!/usr/bin/env python3
"""Cut window audio (16 kHz mono int16 wav) from each consult flac (local, else R2 read-only via rclone, deleted after use).
usage: cut_audio.py OUTDIR NPROC file1.jsonl [file2.jsonl ...]   Resumable: existing non-empty wavs are skipped."""
import sys, os, json, subprocess, collections, time, shutil
import numpy as np, soundfile as sf
from multiprocessing import Pool
OUT = sys.argv[1]; NP = int(sys.argv[2]); FILES = sys.argv[3:]
R2SH = os.path.expanduser("~/oc/fable/stt17-20261202/r2audio.sh")
TMP = os.path.join(os.path.dirname(OUT.rstrip("/")), "tmp_dl")
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)

def wav_path(rid, uid):
    return os.path.join(OUT, uid, rid + ".wav")

def work(item):
    uid, recs = item
    todo = [r for r in recs if not (os.path.exists(wav_path(r["id"], uid)) and os.path.getsize(wav_path(r["id"], uid)) > 1000)]
    if not todo:
        return uid, 0, len(recs), "skip"
    a = recs[0]["audio"]; src = a["local"]; dl = None
    if not os.path.exists(src):
        dl = os.path.join(TMP, uid + ".flac")
        cmd = "source %s; rclone copyto \"ea:eta-audio/%s\" \"%s\" 2>&1 | tail -1" % (R2SH, a["r2"], dl)
        subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=900)
        if not os.path.exists(dl) or os.path.getsize(dl) < 10000:
            return uid, 0, len(recs), "download_failed"
        src = dl
    try:
        p = subprocess.run(["nice", "-n", "8", "ffmpeg", "-v", "error", "-i", src, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, timeout=1500)
        x = np.frombuffer(p.stdout, dtype=np.float32)
        if x.size < 16000:
            return uid, 0, len(recs), "decode_failed"
        os.makedirs(os.path.join(OUT, uid), exist_ok=True)
        n = 0
        for r in todo:
            s0 = int(max(0, r["t0"]) * 16000); s1 = int(min(len(x) / 16000.0, r["t1"]) * 16000)
            if s1 - s0 < 8000:
                continue
            y = np.clip(x[s0:s1], -1.0, 1.0)
            sf.write(wav_path(r["id"], uid), (y * 32767).astype(np.int16), 16000, subtype="PCM_16"); n += 1
        return uid, n, len(recs), "ok"
    except Exception as e:
        return uid, 0, len(recs), "err " + repr(e)[:80]
    finally:
        if dl and os.path.exists(dl):
            os.remove(dl)

if __name__ == "__main__":
    by = collections.defaultdict(list)
    for f in FILES:
        for l in open(f):
            r = json.loads(l); by[r["uid"]].append(r)
    items = sorted(by.items())
    if os.environ.get("REV"): items = items[::-1]
    print("consults", len(items), "windows", sum(len(v) for _, v in items), flush=True)
    t0 = time.time(); bad = collections.Counter(); done = 0
    with Pool(NP) as pool:
        for uid, n, tot, st in pool.imap_unordered(work, items):
            done += 1; bad[st] += 1
            if done % 50 == 0:
                print("%d/%d %s %.0fs" % (done, len(items), dict(bad), time.time() - t0), flush=True)
    print("CUT_DONE", dict(bad), flush=True)
