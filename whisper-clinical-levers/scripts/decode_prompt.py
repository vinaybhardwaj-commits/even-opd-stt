#!/usr/bin/env python3
"""Greedy English decode with an optional per-consult Whisper initial prompt (prompt_ids). Windows of one consult share a prompt and are batched together.
usage: decode_prompt.py MODEL WINDOWS.jsonl AUDIO_DIR PROMPTS.json MODE(a0|a1|a2) OUT.jsonl [bs] [limit]   Resumable. Output {id,uid,hyp,prompt_used}."""
import os, sys, json, time, collections
sys.dont_write_bytecode = True
import numpy as np, torch, soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
M, WJ, AUD, PJ, MODE, OUT = sys.argv[1:7]; BS = int(sys.argv[7]) if len(sys.argv) > 7 else 32; LIM = int(sys.argv[8]) if len(sys.argv) > 8 else 0
P = json.load(open(PJ)); hold = {l.strip() for l in open("data/heldout_uids.txt") if l.strip()}
recs = [json.loads(l) for l in open(WJ) if l.strip()]
assert all(r["uid"] in hold for r in recs), "non-held-out window in prompt decode"
recs = [r for r in recs if os.path.exists(os.path.join(AUD, r["uid"], r["id"] + ".wav"))]
if LIM: recs = recs[:LIM]
def _ids(p):
    good = []
    for l in open(p):
        try: json.loads(l); good.append(l if l.endswith("\n") else l + "\n")
        except ValueError: pass   # truncated line after a VM stop: dropped, window is re-decoded
    open(p, "w").writelines(good)
    return set(json.loads(l)["id"] for l in good)
done = _ids(OUT) if os.path.exists(OUT) else set()
recs = [r for r in recs if r["id"] not in done]
by = collections.OrderedDict()
for r in recs: by.setdefault(r["uid"], []).append(r)
dev = "cuda" if torch.cuda.is_available() else "cpu"; dt = torch.float16 if dev == "cuda" else torch.float32
fe = WhisperFeatureExtractor.from_pretrained(M); tok = WhisperTokenizer.from_pretrained(M)
model = WhisperForConditionalGeneration.from_pretrained(M, torch_dtype=dt, attn_implementation="sdpa").to(dev).eval()
def feats(r):
    x, sr = sf.read(os.path.join(AUD, r["uid"], r["id"] + ".wav"), dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    return fe(x[:480000], sampling_rate=16000, return_tensors="np").input_features[0]
t0 = time.time(); n = 0; npr = 0
with open(OUT, "a") as fo, torch.no_grad():
    for ui, (u, rs) in enumerate(by.items()):
        text = "" if MODE == "a0" else P[u][MODE]
        kw = {}
        if text:
            kw["prompt_ids"] = torch.tensor(tok.get_prompt_ids(text), device=dev)
        for i in range(0, len(rs), BS):
            ch = rs[i:i + BS]; f = torch.tensor(np.stack([feats(r) for r in ch])).to(dev, dt)
            g = model.generate(input_features=f, language="en", task="transcribe", return_timestamps=False, max_new_tokens=220 - (len(kw["prompt_ids"]) if kw else 0) if False else 200, num_beams=1, do_sample=False, **kw)
            hy = tok.batch_decode(g, skip_special_tokens=True)
            for r, h in zip(ch, hy):
                h = h.strip()
                if text and h.startswith(text.strip()): h = h[len(text.strip()):].strip(); PRE = 1   # defensive: strip an echoed prompt
                fo.write(json.dumps({"id": r["id"], "uid": u, "hyp": h, "prompt_used": bool(text)}, ensure_ascii=False) + "\n"); n += 1
            npr += bool(text) * len(ch)
        fo.flush()
        if ui % 20 == 0: print("%d/%d consults, %d windows (%d prompted) %.0fs" % (ui, len(by), n, npr, time.time() - t0), flush=True)
print("DECODE_DONE", n, "windows", npr, "prompted", round(time.time() - t0), "s", flush=True)
