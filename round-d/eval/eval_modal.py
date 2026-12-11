"""Round D phase-2 eval on Modal (app grokbot-round-d-eval): CTranslate2 float16 decode of a HF whisper checkpoint on
  - the frozen 60-clip held-out set (/rd/heldout/wav/rdh-XX.wav, ~180 s each; cut at quiet points into 20-27.5 s chunks), and
  - the W1 torture sets (/rd/torture/manifest.jsonl: halluc 53, tts 160, dec 711 windows, stride 3).
Decoding = the v0.6 contract (greedy, max 440 tokens, compression-ratio retry at T=0.2, collapse() loop guard) with a language mode:
  none   = v0.6 prefix (no language token)        [v0.6 C1 baseline]
  auto   = model-detected language restricted to en/hi/kn/te, then <|lang|> prefix   [Round D models, realistic]
  oracle = held-out clip language from heldout_v1.jsonl (torture sets fall back to auto)
Writes /rd/eval/<tag>/{heldout,halluc,tts,dec}__clean.jsonl (w1_score.py / panel.py score schema). Patient data stays on the private volume.
usage: modal run --detach eval/eval_modal.py --model /rd/work/D-a/best --tag D-a_auto --lang auto"""
import modal
app = modal.App("grokbot-round-d-eval")
eta = modal.Volume.from_name("eta-stt-data"); rd = modal.Volume.from_name("grokbot-round-d")
img = (modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11").apt_install("libsndfile1")
       .pip_install("torch==2.6.0", "torchaudio==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
       .pip_install("ctranslate2==4.5.0", "transformers==4.46.3", "soundfile", "numpy<2", "sentencepiece"))
MAXNEW, CR, BS = 440, 2.4, 32
LANGS = ("en", "hi", "kn", "te")

@app.function(image=img, cpu=8, memory=65536, timeout=3600, volumes={"/vol": eta.read_only(), "/rd": rd})
def convert(src: str, dst: str):
    import os
    from ctranslate2.converters import TransformersConverter
    if os.path.exists(dst + "/model.bin"): return "exists"
    TransformersConverter(src, copy_files=[f for f in ["tokenizer_config.json", "preprocessor_config.json", "vocab.json", "merges.txt", "added_tokens.json",
                          "special_tokens_map.json", "normalizer.json", "tokenizer.json"] if os.path.exists(src + "/" + f)], load_as_float16=True).convert(dst, quantization="float16", force=True)
    rd.commit(); return "converted"

@app.function(image=img, gpu="A10G", cpu=8, memory=32768, timeout=3 * 3600, scaledown_window=60, volumes={"/vol": eta.read_only(), "/rd": rd})
def decode(ct: str, tag: str, lang: str, sets: str = "heldout,halluc,tts,dec", win: int = 30, dev_per_lang: int = 150, rp: float = 1.0, nrng: int = 0):
    """rp / nrng: optional CT2 repetition_penalty / no_repeat_ngram_size (decoder-side loop control; defaults = the v0.6 contract)"""
    import os, json, zlib, time, numpy as np, soundfile as sf, ctranslate2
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
    LO, HI = (20.0, 27.5) if win >= 30 else (14.0, 20.0) if win >= 20 else (10.0, 15.0)   # 30 s / 20 s / 15 s-class windows (15 s: kn/te token density, 12 Dec)
    def quiet_cuts(x, sr=16000, lo_s=LO, hi_s=HI):
        out, s, n, f = [], 0, len(x), int(0.1 * sr)
        while n - s > hi_s * sr:
            lo, hi = s + int(lo_s * sr), s + int(hi_s * sr)
            e = [float(np.sqrt(np.mean(x[i:i + f] ** 2))) for i in range(lo, hi - f, f)]
            c = lo + int(np.argmin(e)) * f + f // 2; out.append((s, c)); s = c
        out.append((s, n)); return out
    def read(p):
        x, sr = sf.read(p, dtype="float32")
        if x.ndim > 1: x = x.mean(1)
        if sr != 16000:
            import torch, torchaudio; x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
        return x
    P = WhisperProcessor.from_pretrained(ct); tok = P.tokenizer
    M = ctranslate2.models.Whisper(ct, device="cuda", compute_type="float16")
    SOT, TRN, NOTS = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|transcribe|>", "<|notimestamps|>"])
    LT = {L: tok.convert_tokens_to_ids("<|%s|>" % L) for L in LANGS}
    def vpath(p): return "/vol/home" + p[len("/home/eta"):] if p.startswith("/home/eta") else p
    def read_row(w):   # trainer's row reader (slice parts of consult audio)
        out, prev = [], None
        for p in w["parts"]:
            with sf.SoundFile(vpath(p["path"])) as f:
                sr = f.samplerate; want = p.get("t1", 0) - p.get("t0", 0)
                if p.get("ref") in ("consult", "slice") or (want > 0 and f.frames / sr > want + 2.0 and p.get("t0") is not None and p.get("ref") not in ("cut_wav", "cut_flac")):
                    f.seek(int(max(0, p["t0"]) * sr)); x = f.read(int(want * sr) + 1, dtype="float32")
                else: x = f.read(dtype="float32")
            if x.ndim > 1: x = x.mean(1)
            if sr != 16000:
                import torch, torchaudio; x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
            if prev is not None: out.append(np.zeros(int(min(2.0, max(0, p["t0"] - prev)) * 16000), np.float32))
            out.append(x); prev = p["t1"]
        return np.concatenate(out)[:480000]
    items = []   # (set, id, path_or_row, oracle_lang)
    if "dev" in sets:   # selection set = Round D dev manifest (never the frozen 60): first dev_per_lang rows per language in a fixed shuffle
        import random
        D = [json.loads(l) for l in open("/rd/manifests/round-d/D-a/dev.jsonl") if l.strip()]; random.Random(7).shuffle(D); cnt = {}
        for r in D:
            L = r["lang"][:2]
            if cnt.get(L, 0) < dev_per_lang: cnt[L] = cnt.get(L, 0) + 1; items.append(("dev", r["id"], r, L))
    if "heldout" in sets:
        for l in open("/rd/heldout/heldout_v1.jsonl"):
            r = json.loads(l); items.append(("heldout", r["clip_id"], "/rd/heldout/wav/%s.wav" % r["clip_id"], r["lang"]))
    for l in open("/rd/torture/manifest.jsonl"):
        r = json.loads(l)
        if r["set"] in sets.split(","): items.append((r["set"], r["id"], "/rd/torture/a/" + r["file"], None))
    chunks = []   # (item_index, chunk_index, features)
    for ii, (sn, i, p, ol) in enumerate(items):
        x = read_row(p) if isinstance(p, dict) else read(p)
        cuts = quiet_cuts(x) if len(x) > (HI + 0.5) * 16000 else [(0, len(x))]
        for ci, (a, b) in enumerate(cuts):
            chunks.append((ii, ci, P.feature_extractor(x[a:b], sampling_rate=16000, return_tensors="np").input_features[0]))
    t0 = time.time(); res = {}
    for s in range(0, len(chunks), BS):
        B = chunks[s:s + BS]
        feats = ctranslate2.StorageView.from_array(np.ascontiguousarray(np.stack([c[2] for c in B]).astype(np.float16)))
        if lang == "none": prompts = [[SOT, TRN, NOTS]] * len(B); lg = [None] * len(B)
        else:
            det = M.detect_language(feats); lg = []
            for k, c in enumerate(B):
                ol = items[c[0]][3]
                if lang == "oracle" and ol in LT: lg.append(ol); continue
                d = {t.strip("<|>"): p for t, p in det[k]}; lg.append(max(LANGS, key=lambda L: d.get(L, 0.0)))
            prompts = [[SOT, LT[L], TRN, NOTS] for L in lg]
        r1 = M.generate(feats, prompts, beam_size=1, max_length=MAXNEW, suppress_blank=False, repetition_penalty=rp, no_repeat_ngram_size=nrng)   # allow an immediate end-of-text (empty output) for every model
        ids = [r.sequences_ids[0] for r in r1]; txt = [tok.decode(q, skip_special_tokens=True).strip() for q in ids]
        loopi = [j for j, t in enumerate(txt) if len(t) >= 100 and cratio(t) > CR]; final = list(txt)
        if loopi:
            sub = ctranslate2.StorageView.from_array(np.ascontiguousarray(np.stack([B[j][2] for j in loopi]).astype(np.float16)))
            r2 = M.generate(sub, [prompts[j] for j in loopi], beam_size=1, sampling_topk=0, sampling_temperature=0.2, max_length=MAXNEW, repetition_penalty=rp, no_repeat_ngram_size=nrng)
            for q, j in enumerate(loopi):
                t2 = tok.decode(r2[q].sequences_ids[0], skip_special_tokens=True).strip()
                if cratio(t2) < cratio(txt[j]): final[j] = t2
        for j, c in enumerate(B):
            res.setdefault(c[0], []).append({"ci": c[1], "text": collapse(final[j]), "raw": txt[j], "cap": len(ids[j]) >= MAXNEW - 1, "loop": j in loopi, "lang": lg[j]})
    O = "/rd/eval/" + tag; os.makedirs(O, exist_ok=True); files = {}
    for ii, (sn, i, p, ol) in enumerate(items):
        segs = sorted(res.get(ii, []), key=lambda z: z["ci"])
        files.setdefault(sn, []).append(json.dumps({"id": i, "text": " ".join(z["text"] for z in segs if z["text"]).strip(), "raw": " ".join(z["raw"] for z in segs if z["raw"]).strip(),
                            "cap": any(z["cap"] for z in segs), "segs": [{"raw": z["raw"], "cap": z["cap"], "lang": z["lang"]} for z in segs],
                            "lang": max(set(z["lang"] for z in segs if z["lang"]) or {None}, key=lambda L: sum(z["lang"] == L for z in segs))}, ensure_ascii=False))
    files = {sn: "\n".join(v) + "\n" for sn, v in files.items()}
    import shutil
    for sn, txt in files.items():   # write to local disk first, then one copy into the volume (an in-place multi-file write came back zero-filled once)
        open("/tmp/%s__clean.jsonl" % sn, "w").write(txt); shutil.copyfile("/tmp/%s__clean.jsonl" % sn, "%s/%s__clean.jsonl" % (O, sn))
    rd.commit(); return {"tag": tag, "items": len(items), "chunks": len(chunks), "s": round(time.time() - t0), "files": files}

@app.function(image=img, cpu=8, memory=98304, timeout=3600, volumes={"/rd": rd})
def average(srcs: str, out: str):
    """uniform weight average of HF checkpoints (comma-separated dirs) -> out (checkpoint averaging candidate)"""
    import torch, shutil, os
    from transformers import WhisperForConditionalGeneration
    P = srcs.split(","); M = WhisperForConditionalGeneration.from_pretrained(P[0], torch_dtype=torch.float32); sd = {k: v.clone() for k, v in M.state_dict().items()}
    for q in P[1:]:
        for k, v in WhisperForConditionalGeneration.from_pretrained(q, torch_dtype=torch.float32).state_dict().items(): sd[k] += v
    for k in sd: sd[k] /= len(P)
    M.load_state_dict(sd); M.save_pretrained(out)
    for f in ("preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "normalizer.json", "tokenizer.json"):
        if os.path.exists(P[0] + "/" + f): shutil.copy(P[0] + "/" + f, out)
    rd.commit(); return out

@app.local_entrypoint()
def main(model: str, tag: str, lang: str = "auto", ct: str = "", sets: str = "heldout,halluc,tts,dec", win: int = 30, avg: str = "", rp: float = 1.0, nrng: int = 0):
    ct = ct or "/rd/models/ct2-" + tag.split("_")[0]
    import os
    if avg: print(average.remote(avg, model))
    print(convert.remote(model, ct)); r = decode.remote(ct, tag, lang, sets, win, 150, rp, nrng)
    O = os.environ.get("RD_EVAL_LOCAL", "/workspace/round-d/private/evals") + "/" + tag; os.makedirs(O, exist_ok=True)
    for sn, txt in r.pop("files").items(): open("%s/%s__clean.jsonl" % (O, sn), "w").write(txt)
    print(r, "->", O)
