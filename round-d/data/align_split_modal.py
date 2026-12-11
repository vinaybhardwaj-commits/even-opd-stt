"""Round D re-cut (Modal, Ale's workspace). For every training row longer than MAXSEG s, force-align its label text to
the audio with torchaudio MMS_FA (uroman romanisation, star token for unalignable bits) and Silero VAD, then:
  * split the row at the widest inter-word pauses into pieces of <= MAXSEG s (pieces keep the original words),
  * mine non-speech stretches (>= 2 s gap between aligned words, Silero speech < 10%) as empty-target candidates.
Row boundaries themselves are Saaras' chunk timestamps (the manifests' parts t0/t1); this only subdivides long chunks.
Audio is read from Vinay's volume eta-stt-data, mounted READ-ONLY. Inputs/outputs live on the private volume grokbot-round-d.
  modal run align_split_modal.py --inp /rd/in/long_rows.jsonl --out /rd/out/align   (shards run in parallel, max 4 GPUs)"""
import modal, os, json
app = modal.App("grokbot-round-d-align")
src = modal.Volume.from_name("eta-stt-data").read_only()
rd = modal.Volume.from_name("grokbot-round-d", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libsndfile1")
         .pip_install("torch==2.6.0", "torchaudio==2.6.0", "soundfile", "numpy<2.3", "uroman", "silero-vad==5.1.2", "onnxruntime"))
MAXSEG, MINSEG = 20.0, 1.0

@app.function(image=image, gpu="A10G", cpu=8.0, memory=32768, volumes={"/vol": src, "/rd": rd}, timeout=4 * 3600, scaledown_window=60, max_containers=4)
def shard(inp, out, k, n, limit=0):
    import numpy as np, soundfile as sf, torch, torchaudio, re, time, unicodedata
    from concurrent.futures import ThreadPoolExecutor
    from silero_vad import load_silero_vad, get_speech_timestamps
    import uroman as ur
    U = ur.Uroman(); vad = load_silero_vad(onnx=True); torch.set_num_threads(4); TM = {'em': 0.0, 'fa': 0.0, 'vad': 0.0, 'wait': 0.0}
    B = torchaudio.pipelines.MMS_FA; M = B.get_model(with_star=True).cuda().eval(); DICT = B.get_dict(star="*")
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(l) for i, l in enumerate(open(inp)) if i % n == k]
    if limit: rows = rows[:limit]
    op = f"{out}/align_{k:02d}of{n:02d}.jsonl"; done = set()
    if os.path.exists(op):
        for l in open(op):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    def vpath(p): return "/vol/home" + p[len("/home/eta"):] if p.startswith("/home/eta") else p
    def load(r):
        """same as train_v06 read(): whole file, or a [t0,t1] slice; 16 kHz mono; parts joined with min(2 s, gap) of zeros.
        returns audio + map of (concat_start, concat_end, part_idx, file_offset)"""
        out_, mp, pos, prev = [], [], 0, None
        for j, p in enumerate(r["parts"]):
            path = vpath(p["path"])
            with sf.SoundFile(path) as f:
                sr = f.samplerate; want = p.get("t1", 0) - p.get("t0", 0)
                if p.get("ref") in ("consult", "slice") or (want > 0 and f.frames / sr > want + 2.0 and p.get("t0") is not None and p.get("ref") not in ("cut_wav", "cut_flac")):
                    off = max(0, p["t0"]); f.seek(int(off * sr)); x = f.read(int(want * sr) + 1, dtype="float32")
                else: off = 0.0; x = f.read(dtype="float32")
            if x.ndim > 1: x = x.mean(1)
            if sr != 16000: x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
            if prev is not None:
                g = int(min(2.0, max(0, p["t0"] - prev)) * 16000); out_.append(np.zeros(g, np.float32)); pos += g
            mp.append((pos / 16000, (pos + len(x)) / 16000, j, off)); out_.append(x.astype(np.float32)); pos += len(x); prev = p.get("t1")
        return np.concatenate(out_), mp
    def rom(w):
        s = U.romanize_string(w).lower(); s = unicodedata.normalize("NFKD", s)
        return "".join(c for c in s if c in DICT and c != "*")
    pool = ThreadPoolExecutor(6)
    def prep(r):
        try: return r, load(r), None
        except Exception as e: return r, None, repr(e)[:200]
    todo = [r for r in rows if r["id"] not in done]; t0 = time.time(); nok = 0
    with open(op, "a") as fo:
        for r, la, err in pool.map(prep, todo):
            if la is None: fo.write(json.dumps({"id": r["id"], "err": err}) + "\n"); continue
            x, mp = la; dur = len(x) / 16000
            words = r["text"].split(); rw = [rom(w) for w in words]
            res = {"id": r["id"], "dur": round(dur, 3), "map": mp}
            try:
                t1 = time.time()
                with torch.inference_mode():
                    em, _ = M(torch.from_numpy(x).cuda()[None]); em = torch.log_softmax(em, -1)
                torch.cuda.synchronize(); TM['em'] += time.time() - t1; t1 = time.time()
                idx = [i for i, s in enumerate(rw) if s]
                if not idx: raise ValueError("no alignable words")
                toks = [DICT[c] for i in idx for c in rw[i]]
                ali, sc = torchaudio.functional.forced_align(em, torch.tensor([toks], dtype=torch.int32, device="cuda"), blank=0)
                ali, sc = ali.cpu(), sc.cpu(); em_frames = em.shape[1]
                spans = torchaudio.functional.merge_tokens(ali[0], sc[0].exp()); TM['fa'] += time.time() - t1
                fr = x.shape[0] / em_frames / 16000; ws, k2 = [None] * len(words), 0
                for i in idx:
                    sp = spans[k2:k2 + len(rw[i])]; k2 += len(rw[i])
                    ws[i] = (round(sp[0].start * fr, 3), round(sp[-1].end * fr, 3), round(float(sum(s.score for s in sp) / len(sp)), 3))
                # unalignable words (digits, punctuation) inherit the neighbour boundary
                for i in range(len(ws)):
                    if ws[i] is None:
                        a = next((ws[j][1] for j in range(i - 1, -1, -1) if ws[j]), 0.0); b = next((ws[j][0] for j in range(i + 1, len(ws)) if ws[j]), a)
                        ws[i] = (a, max(a, b), None)
                res["words"] = ws; res["score"] = round(float(np.mean([w[2] for w in ws if w[2] is not None])), 3)
            except Exception as e:
                res["err"] = "align:" + repr(e)[:150]
            t1 = time.time()
            try:
                ts = get_speech_timestamps(torch.from_numpy(x), vad, sampling_rate=16000)
                res["vad"] = [(round(t["start"] / 16000, 2), round(t["end"] / 16000, 2)) for t in ts]
            except Exception as e: res["vad_err"] = repr(e)[:100]
            TM['vad'] += time.time() - t1
            fo.write(json.dumps(res, ensure_ascii=False) + "\n"); nok += 1
            if nok % 500 == 0: fo.flush(); rd.commit(); print(k, nok, len(todo), round(time.time() - t0), {a: round(b) for a, b in TM.items()}, flush=True)
    rd.commit(); return {"shard": k, "rows": len(rows), "new": nok, "s": round(time.time() - t0), "tm": {a: round(b, 1) for a, b in TM.items()}}

@app.local_entrypoint()
def main(inp: str = "/rd/in/long_rows.jsonl", out: str = "/rd/out/align", n: int = 4, limit: int = 0):
    for r in shard.starmap([(inp, out, k, n, limit) for k in range(n)]): print(r)
