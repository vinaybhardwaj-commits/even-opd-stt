"""v0.6 C1 cap-440 decode of every Round D segment (label-fusion input). Mirrors decode_consults_v06.py: no language token,
greedy, max_new 440, compression-ratio retry at T=0.2 (>2.4 on >=100 chars), loop-guard collapse. No prompts.
Reads manifests (slice parts) from grokbot-round-d, audio + weights from eta-stt-data (read-only). Output per row:
{"id", "text", "raw", "ntok", "cap", "loop"} -> /rd/<out>/dec_KKofNN.jsonl (resumable).
usage: modal run --detach data/v06_decode_modal.py --inp /rd/manifests/round-d/D-a/main.jsonl --out /rd/out/v06dec --n 8"""
import modal
app = modal.App("grokbot-round-d-v06dec")
eta = modal.Volume.from_name("eta-stt-data"); rd = modal.Volume.from_name("grokbot-round-d")
img = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libsndfile1")
       .pip_install("torch==2.6.0", "torchaudio==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
       .pip_install("transformers==4.46.3", "soundfile", "numpy<2", "accelerate"))
W = "/vol/home/oc/fable/v05-20261206/recipe/work/v06C1prod/best"
MAXNEW, CR, BS = 440, 2.4, 32

@app.function(image=img, gpu="A10G", cpu=6, memory=32768, timeout=6 * 3600, max_containers=8, scaledown_window=60,
              volumes={"/vol": eta.read_only(), "/rd": rd})
def shard(inp, out, k, n):
    import os, json, zlib, time, numpy as np, soundfile as sf, torch, torchaudio
    from concurrent.futures import ThreadPoolExecutor
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    def collapse(t, maxk=2):
        w = t.split()
        for m in range(1, 9):
            o, i = [], 0
            while i < len(w):
                g = w[i:i + m]; c = 1
                while len(g) == m and w[i + c * m:i + (c + 1) * m] == g: c += 1
                if c >= 3: o += g * maxk; i += c * m
                else: o.append(w[i]); i += 1
            w = o
        return " ".join(w)
    def cratio(t): b = t.encode(); return len(b) / max(1, len(zlib.compress(b)))
    def vpath(p): return "/vol/home" + p[len("/home/eta"):] if p.startswith("/home/eta") else p
    def load(r):
        xs, prev = [], None
        for p in r["parts"]:
            with sf.SoundFile(vpath(p["path"])) as f:
                sr = f.samplerate; want = p.get("t1", 0) - p.get("t0", 0)
                if p.get("ref") in ("consult", "slice") or (want > 0 and f.frames / sr > want + 2.0 and p.get("t0") is not None and p.get("ref") not in ("cut_wav", "cut_flac")):
                    f.seek(int(max(0, p["t0"]) * sr)); x = f.read(int(want * sr) + 1, dtype="float32")
                else: x = f.read(dtype="float32")
            if x.ndim > 1: x = x.mean(1)
            if sr != 16000: x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
            if prev is not None: xs.append(np.zeros(int(min(2.0, max(0, p["t0"] - prev)) * 16000), np.float32))
            xs.append(x); prev = p.get("t1")
        return np.concatenate(xs)[: 30 * 16000]
    P = WhisperProcessor.from_pretrained(W); P.tokenizer.set_prefix_tokens(language=None, task="transcribe", predict_timestamps=False); pre = P.tokenizer.prefix_tokens
    M = WhisperForConditionalGeneration.from_pretrained(W, torch_dtype=torch.float16).cuda().eval(); M.generation_config.forced_decoder_ids = None
    rows = [json.loads(l) for l in open(inp)][k::n]
    os.makedirs(out, exist_ok=True); op = f"{out}/dec_{k:02d}of{n:02d}.jsonl"; done = set()
    if os.path.exists(op):
        for l in open(op):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    todo = [r for r in rows if r["id"] not in done and r.get("text") != "" and "dup_of" not in r]
    todo.sort(key=lambda r: len(r.get("text") or ""))   # similar target lengths per batch: less time stalled on the longest row
    TM = {"load_wait": 0.0, "gen": 0.0, "retry": 0.0}
    pool = ThreadPoolExecutor(6); t0 = time.time(); nd = 0
    def prep(r):
        try: return r, load(r)
        except Exception as e: return r, None
    it = pool.map(prep, todo)
    with open(op, "a") as fo:
        while True:
            batch = []; tw = time.time()
            for r, x in it:
                if x is None: fo.write(json.dumps({"id": r["id"], "err": "load"}) + "\n"); continue
                batch.append((r, x))
                if len(batch) == BS: break
            if not batch: break
            TM["load_wait"] += time.time() - tw; tg = time.time()
            f = P.feature_extractor([x for _, x in batch], sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
            di = torch.tensor([pre] * f.shape[0], device="cuda")
            with torch.no_grad(): g = M.generate(input_features=f, decoder_input_ids=di, max_new_tokens=MAXNEW, num_beams=1, do_sample=False)
            TM["gen"] += time.time() - tg; tg = time.time()
            ntok = [(int((row != P.tokenizer.eos_token_id).sum()) - len(pre)) for row in g]
            txt = [t.strip() for t in P.tokenizer.batch_decode(g, skip_special_tokens=True)]
            for j, t in enumerate(txt):
                loop = len(t) >= 100 and cratio(t) > CR
                if loop:
                    with torch.no_grad(): g2 = M.generate(input_features=f[j:j + 1], decoder_input_ids=di[j:j + 1], max_new_tokens=MAXNEW, num_beams=1, do_sample=True, temperature=0.2)
                    t2 = P.tokenizer.batch_decode(g2, skip_special_tokens=True)[0].strip()
                    if cratio(t2) < cratio(t): t = t2
                r = batch[j][0]
                fo.write(json.dumps({"id": r["id"], "text": collapse(t), "raw": txt[j], "ntok": ntok[j], "cap": ntok[j] >= MAXNEW - 1, "loop": loop}, ensure_ascii=False) + "\n")
            TM["retry"] += time.time() - tg; nd += len(batch)
            if nd % (BS * 40) == 0: fo.flush(); rd.commit(); print(k, nd, len(todo), round(time.time() - t0), {a: round(b) for a, b in TM.items()}, flush=True)
    rd.commit(); return {"shard": k, "rows": len(todo), "s": round(time.time() - t0), "tm": {a: round(b) for a, b in TM.items()}}

@app.local_entrypoint()
def main(inp: str, out: str = "/rd/out/v06dec", n: int = 8):
    for r in shard.starmap([(inp, out, k, n) for k in range(n)]): print(r)
