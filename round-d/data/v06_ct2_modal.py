"""Fast batched v0.6 C1 relabel decoder: CTranslate2 (float16) conversion of the v0.6 weights + batched greedy decode.
Same decoding contract as decode_consults_v06.py: no language token, greedy, max_new 440, compression-ratio retry at
T=0.2 (>2.4 on >=100 chars, batched), loop-guard collapse. Manifest rows (slice parts) from grokbot-round-d; audio and
weights from eta-stt-data (read-only). Output per row: {"id","text","raw","ntok","cap","loop"} -> /rd/<out>/dec_KKofNN.jsonl.
usage: modal run data/v06_ct2_modal.py::convert
       modal run --detach data/v06_ct2_modal.py --inp /rd/manifests/round-d/D-a/main.jsonl --out /rd/out/v06ct2 --n 8"""
import modal
app = modal.App("grokbot-round-d-v06ct2")
eta = modal.Volume.from_name("eta-stt-data"); rd = modal.Volume.from_name("grokbot-round-d")
img = (modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11").apt_install("libsndfile1")
       .pip_install("torch==2.6.0", "torchaudio==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
       .pip_install("ctranslate2==4.5.0", "transformers==4.46.3", "soundfile", "numpy<2", "sentencepiece"))
W = "/vol/home/oc/fable/v05-20261206/recipe/work/v06C1prod/best"; CT = "/rd/models/v06-ct2"
MAXNEW, CR, BS = 440, 2.4, 48

@app.function(image=img, cpu=8, memory=65536, timeout=3600, volumes={"/vol": eta.read_only(), "/rd": rd})
def convert():
    import ctranslate2, os, shutil
    from ctranslate2.converters import TransformersConverter
    TransformersConverter(W, copy_files=["tokenizer_config.json", "preprocessor_config.json", "vocab.json", "merges.txt", "added_tokens.json",
                                         "special_tokens_map.json", "normalizer.json"], load_as_float16=True).convert(CT, quantization="float16", force=True)
    rd.commit(); return os.listdir(CT)

@app.function(image=img, gpu="A10G", cpu=6, memory=24576, timeout=8 * 3600, max_containers=8, scaledown_window=60,
              volumes={"/vol": eta.read_only(), "/rd": rd})
def shard(inp, out, k, n):
    import os, json, zlib, time, numpy as np, soundfile as sf, torch, torchaudio, ctranslate2
    from concurrent.futures import ThreadPoolExecutor
    from transformers import WhisperProcessor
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
    P = WhisperProcessor.from_pretrained(CT)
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
        x = np.concatenate(xs)[: 30 * 16000]
        return P.feature_extractor(x, sampling_rate=16000, return_tensors="np").input_features[0]
    M = ctranslate2.models.Whisper(CT, device="cuda", compute_type="float16")
    tok = P.tokenizer; prompt = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|transcribe|>", "<|notimestamps|>"])
    rows = [json.loads(l) for l in open(inp)][k::n]
    os.makedirs(out, exist_ok=True); op = f"{out}/dec_{k:02d}of{n:02d}.jsonl"; done = set()
    if os.path.exists(op):
        for l in open(op):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    todo = [r for r in rows if r["id"] not in done and r.get("text") != "" and "dup_of" not in r]
    todo.sort(key=lambda r: len(r.get("text") or ""))
    pool = ThreadPoolExecutor(12); t0 = time.time(); nd = 0; TM = {"wait": 0.0, "gen": 0.0}
    def prep(r):
        try: return r, load(r)
        except Exception: return r, None
    it = pool.map(prep, todo)
    with open(op, "a") as fo:
        while True:
            batch = []; tw = time.time()
            for r, f in it:
                if f is None: fo.write(json.dumps({"id": r["id"], "err": "load"}) + "\n"); continue
                batch.append((r, f))
                if len(batch) == BS: break
            if not batch: break
            TM["wait"] += time.time() - tw; tg = time.time()
            feats = ctranslate2.StorageView.from_array(np.ascontiguousarray(np.stack([f for _, f in batch]).astype(np.float16)))
            res = M.generate(feats, [prompt] * len(batch), beam_size=1, max_length=MAXNEW, suppress_blank=True)
            ids = [r.sequences_ids[0] for r in res]
            txt = [tok.decode(s, skip_special_tokens=True).strip() for s in ids]
            loopi = [j for j, t in enumerate(txt) if len(t) >= 100 and cratio(t) > CR]
            final = list(txt)
            if loopi:
                sub = ctranslate2.StorageView.from_array(np.ascontiguousarray(np.stack([batch[j][1] for j in loopi]).astype(np.float16)))
                r2 = M.generate(sub, [prompt] * len(loopi), beam_size=1, sampling_topk=0, sampling_temperature=0.2, max_length=MAXNEW)
                for q, j in enumerate(loopi):
                    t2 = tok.decode(r2[q].sequences_ids[0], skip_special_tokens=True).strip()
                    if cratio(t2) < cratio(txt[j]): final[j] = t2
            TM["gen"] += time.time() - tg
            for j, (r, _) in enumerate(batch):
                fo.write(json.dumps({"id": r["id"], "text": collapse(final[j]), "raw": txt[j], "ntok": len(ids[j]), "cap": len(ids[j]) >= MAXNEW - 1,
                                     "loop": j in loopi}, ensure_ascii=False) + "\n")
            nd += len(batch)
            if nd % (BS * 25) == 0: fo.flush(); rd.commit(); print(k, nd, len(todo), round(time.time() - t0), {a: round(b) for a, b in TM.items()}, flush=True)
    rd.commit(); return {"shard": k, "rows": len(todo), "s": round(time.time() - t0), "tm": {a: round(b) for a, b in TM.items()}}

@app.local_entrypoint()
def main(inp: str, out: str = "/rd/out/v06ct2", n: int = 8):
    for r in shard.starmap([(inp, out, k, n) for k in range(n)]): print(r)
