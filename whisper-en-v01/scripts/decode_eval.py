#!/usr/bin/env python3
"""Greedy English decode of a windows jsonl with a HF Whisper model (fp16, forced en/transcribe, no timestamps) -> jsonl {id,hyp,ref}.
usage: decode_eval.py MODEL WINDOWS.jsonl AUDIO_DIR OUT.jsonl [bs] [limit]   Resumable (skips ids already in OUT)."""
import os, sys, json, time
sys.dont_write_bytecode = True
import numpy as np, torch, soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
M, WJ, AUD, OUT = sys.argv[1:5]; BS = int(sys.argv[5]) if len(sys.argv) > 5 else 32; LIM = int(sys.argv[6]) if len(sys.argv) > 6 else 0
recs = [json.loads(l) for l in open(WJ) if l.strip()]
if LIM: recs = recs[:LIM]
recs = [r for r in recs if os.path.exists(os.path.join(AUD, r["uid"], r["id"] + ".wav"))]
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["id"] for l in open(OUT) if l.strip()}
recs = [r for r in recs if r["id"] not in done]; recs.sort(key=lambda r: r["dur"])
dev = "cuda" if torch.cuda.is_available() else "cpu"; dt = torch.float16 if dev == "cuda" else torch.float32
fe = WhisperFeatureExtractor.from_pretrained(M); tok = WhisperTokenizer.from_pretrained(M)
model = WhisperForConditionalGeneration.from_pretrained(M, torch_dtype=dt, attn_implementation="sdpa").to(dev).eval()
class DS(torch.utils.data.Dataset):
    def __len__(s): return len(recs)
    def __getitem__(s, i):
        r = recs[i]; x, sr = sf.read(os.path.join(AUD, r["uid"], r["id"] + ".wav"), dtype="float32")
        if x.ndim > 1: x = x.mean(1)
        return torch.tensor(fe(x[:480000], sampling_rate=16000, return_tensors="np").input_features[0])
dl = torch.utils.data.DataLoader(DS(), batch_size=BS, num_workers=6 if dev == "cuda" else 0)
t0 = time.time(); n = 0
with open(OUT, "a") as fo, torch.no_grad():
    for bi, f in enumerate(dl):
        g = model.generate(input_features=f.to(dev, dt), language="en", task="transcribe", return_timestamps=False, max_new_tokens=220, num_beams=1, do_sample=False)
        hy = tok.batch_decode(g, skip_special_tokens=True)
        for r, h in zip(recs[bi * BS:(bi + 1) * BS], hy):
            fo.write(json.dumps({"id": r["id"], "hyp": h.strip(), "ref": r.get("text")}, ensure_ascii=False) + "\n"); n += 1
        fo.flush()
        if bi % 20 == 0: print("%d/%d %.0fs" % (n, len(recs), time.time() - t0), flush=True)
print("DECODE_DONE", n, "windows", round(time.time() - t0), "s", flush=True)
