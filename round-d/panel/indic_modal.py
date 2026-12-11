"""IndicConformer-600M (ai4bharat/indic-conformer-600m-multilingual) panel member on Modal, CPU-only, private volume.
Weights live on the private volume grokbot-round-d:/models/indic-conformer-600m (no HF token in Modal).
Input  /rd/<inp> jsonl: {"id", "wav" (path under /rd), "lang" in kn|hi|te|...}. English rows are skipped (model has no English).
Output /rd/<out> jsonl: {"id", "lang", "text", "chunks", "secs"}. Resumable.
usage: modal run panel/indic_modal.py --inp panel/indic_in.jsonl --out panel/indic_out.jsonl"""
import modal
app = modal.App("grokbot-round-d-indic")
vol = modal.Volume.from_name("grokbot-round-d")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.6.0", "torchaudio==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
       .pip_install("transformers==4.46.3", "onnxruntime==1.20.1", "numpy<2", "soundfile", "huggingface_hub"))
SR, MAXC = 16000, 28.0
SUPPORTED = {"as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"}

def cuts(x, MAXC=MAXC):
    """Split at the quietest 100 ms frame between 20 s and 28 s, so each chunk is <= 28 s."""
    import numpy as np
    out, s, n, f = [], 0, len(x), int(0.1 * SR)
    while n - s > MAXC * SR:
        lo, hi = s + int(MAXC * 0.6 * SR), s + int(MAXC * SR)
        e = [float(np.sqrt(np.mean(x[i:i + f] ** 2))) for i in range(lo, hi - f, f)]
        c = lo + int(np.argmin(e)) * f + f // 2
        out.append((s, c)); s = c
    out.append((s, n)); return out

@app.function(image=img, volumes={"/rd": vol}, cpu=16, memory=16384, timeout=3 * 3600, scaledown_window=60)
def run(inp, out, decoding="rnnt", maxc=MAXC, limit=0):
    import os, sys, json, time, numpy as np, soundfile as sf, torch
    os.environ["HF_HUB_OFFLINE"] = "1"
    M = "/rd/models/indic-conformer-600m"; sys.path.insert(0, M)
    import model_onnx
    cfg = model_onnx.IndicASRConfig.from_pretrained(M); cfg.ts_folder = M
    model = model_onnx.IndicASRModel(cfg); torch.set_num_threads(16)
    rows = [json.loads(l) for l in open("/rd/" + inp)]
    rows = [r for r in rows if (r.get("lang") or "")[:2] in SUPPORTED][: limit or None]
    op = "/rd/" + out; done = set()
    if os.path.exists(op):
        for l in open(op):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    n = 0
    with open(op, "a") as fo:
        for r in rows:
            L = (r.get("lang") or "")[:2]
            if r["id"] in done or L not in SUPPORTED: continue
            t0 = time.time(); x, sr = sf.read("/rd/" + r["wav"], dtype="float32")
            if x.ndim > 1: x = x.mean(1)
            assert sr == SR, (r["id"], sr)
            parts = []
            for a, b in cuts(x, maxc):
                if b - a < int(0.3 * SR): continue
                with torch.no_grad():
                    parts.append(str(model(torch.from_numpy(x[a:b]).unsqueeze(0), L, decoding)).strip())
            fo.write(json.dumps({"id": r["id"], "lang": L, "text": " ".join(p for p in parts if p), "chunks": len(parts),
                                 "secs": round(time.time() - t0, 2), "decoding": decoding, "maxc": maxc}, ensure_ascii=False) + "\n"); fo.flush(); n += 1
            if n % 20 == 0: vol.commit(); print(n, flush=True)
    vol.commit(); return n

@app.local_entrypoint()
def main(inp: str, out: str, decoding: str = "rnnt", maxc: float = MAXC, limit: int = 0):
    print("done", run.remote(inp, out, decoding, maxc, limit))
