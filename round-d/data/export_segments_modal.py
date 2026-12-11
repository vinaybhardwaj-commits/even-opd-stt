"""Export training-row audio (row = concatenated parts, as the trainer reads it) to OGG/Opus 16 kHz mono tars on the PRIVATE volume grokbot-round-d,
for the Saaras v3 relabel of D-b disagreement rows (the box downloads the tars and calls the gateway; no key goes to Modal).
usage: modal run --detach data/export_segments_modal.py --inp /rd/work_db/disagree.jsonl --out /rd/seg/db --n 8"""
import modal, os, io, json, tarfile, time
app = modal.App("grokbot-round-d-export")
eta = modal.Volume.from_name("eta-stt-data"); rd = modal.Volume.from_name("grokbot-round-d")
img = modal.Image.debian_slim(python_version="3.11").apt_install("libsndfile1").pip_install("soundfile", "numpy<2", "scipy")

def vpath(p): return "/vol/home" + p[len("/home/eta"):] if p.startswith("/home/eta") else p
def read_part(p):
    import soundfile as sf, numpy as np
    with sf.SoundFile(vpath(p["path"])) as f:
        sr = f.samplerate; want = p.get("t1", 0) - p.get("t0", 0)
        if p.get("ref") in ("consult", "slice") or (want > 0 and f.frames / sr > want + 2.0 and p.get("t0") is not None and p.get("ref") not in ("cut_wav", "cut_flac")):
            f.seek(int(max(0, p["t0"]) * sr)); x = f.read(int(want * sr) + 1, dtype="float32")
        else: x = f.read(dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    if sr != 16000:
        from scipy.signal import resample_poly; from math import gcd; g = gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    return x
def audio(w):
    import numpy as np
    out = []; prev = None
    for p in w["parts"]:
        x = read_part(p)
        if prev is not None: out.append(np.zeros(int(min(2.0, max(0, p["t0"] - prev)) * 16000), dtype="float32"))
        out.append(x); prev = p["t1"]
    return np.concatenate(out)[:480000]

@app.function(image=img, cpu=4, memory=8192, timeout=4 * 3600, volumes={"/vol": eta.read_only(), "/rd": rd}, max_containers=16, scaledown_window=60)
def shard(inp: str, out: str, k: int, n: int):
    import soundfile as sf
    R = [json.loads(l) for i, l in enumerate(open(inp)) if l.strip() and i % n == k]
    os.makedirs(out, exist_ok=True); t0 = time.time(); bad = 0
    with tarfile.open(f"{out}/seg_{k:02d}of{n:02d}.tar", "w") as tf:
        for w in R:
            try:
                x = audio(w); b = io.BytesIO(); sf.write(b, x, 16000, format="OGG", subtype="OPUS"); data = b.getvalue()
                ti = tarfile.TarInfo(w["id"].replace("/", "_") + ".ogg"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
            except Exception as e: bad += 1; print("ERR", w.get("id"), type(e).__name__, e)
    rd.commit(); print({"shard": k, "rows": len(R), "bad": bad, "s": round(time.time() - t0)}); return bad

@app.local_entrypoint()
def main(inp: str, out: str, n: int = 8):
    print(sum(shard.starmap([(inp, out, k, n) for k in range(n)])), "bad rows")
