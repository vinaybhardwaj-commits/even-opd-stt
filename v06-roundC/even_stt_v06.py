"""ROUND C copy (even_stt_v06.py): train_v06.py (prompted rows, ext stream, synth 0.05) + decode_consults_v06.py (loop guard, hints). Original docstring: Modal App "eta-stt-v05": v0.5 whisper training (resumable, chained by the driver) + eval decode (held-out consults, held-out windows, FLEURS guard).
Same conventions as modal-20261206/even_stt.py: Volume eta-stt-data at /vol, /home/eta -> /vol/home, gpu from ETA_GPU, timeout from ETA_MAX_S, max_containers=1, never warm.
Started ONLY via ~/oc/fable/modal-20261206/guard/mrun.sh (run from this directory):  mrun.sh <job> A100-80GB <hours> even_stt_v05.py --job train|eval|fleurs ...
Volume layout (t4 path with /home/eta -> /home):  <RT>=/home/oc/fable/v05-20261206/recipe   manifests: <RT>/manifests/<name>/{main,synth,pool,dev}.jsonl   runs: <RT>/work/<run>/   evals: <RT>/out/modal/eval_<tag>/"""
import os, sys, json, time, subprocess, threading
import modal

app = modal.App("eta-stt-v06")
GPU = (os.environ.get("ETA_GPU", "A100-80GB") if os.environ.get("ETA_GPU") != "CPU" else None); MAXS = int(os.environ.get("ETA_MAX_S", "3600"))
vol = modal.Volume.from_name("eta-stt-data")
PIP = ["transformers==4.48.3", "accelerate==1.2.1", "rapidfuzz", "soundfile", "librosa", "numpy<2", "sentencepiece", "jiwer", "protobuf", "safetensors", "tokenizers"]
image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libsndfile1")
         .pip_install("torch==2.5.1", "torchaudio==2.5.1", extra_index_url="https://download.pytorch.org/whl/cu124").pip_install(*PIP)
         .add_local_dir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"), "/app/scripts", copy=True))
NG = int(GPU.split(":")[1]) if GPU and ":" in GPU else 1; GBASE = GPU.split(":")[0] if GPU else "CPU"   # ETA_GPU like A100-80GB:4
RATE = {"A100-80GB": 2.69 / 3600, "A100-40GB": 2.19 / 3600, "H100": 4.29 / 3600, "L40S": 1.99 / 3600, "L4": 0.74 / 3600, "T4": 0.54 / 3600}
FABLE = "/home/eta/oc/fable"; RT = FABLE + "/v05-20261206/recipe"; V04 = FABLE + "/unified-v04-20261206"; WFT = FABLE + "/whisperft-20261206"; CTX = FABLE + "/whisperft-ctx-20261206"


def _setup():
    os.makedirs("/vol/home", exist_ok=True)
    if not os.path.exists("/home/eta"): os.symlink("/vol/home", "/home/eta")
    os.environ.update(HOME="/home/eta", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", LC_ALL="C.UTF-8", TOKENIZERS_PARALLELISM="false", HF_HOME="/home/eta/.cache/huggingface", PYTHONUNBUFFERED="1")


class _Committer:
    """vol.commit() every 60 s so the 15-min checkpoints survive preemption; final commit on exit"""
    def __init__(self, every=60): self.stop = threading.Event(); self.every = every; self.t = threading.Thread(target=self._run, daemon=True)
    def _run(self):
        while not self.stop.wait(self.every):
            try: vol.commit()
            except Exception as e: print("commit failed (will retry):", e, flush=True)
    def __enter__(self): self.t.start(); return self
    def __exit__(self, *a):
        self.stop.set()
        for i in range(5):
            try: vol.commit(); return
            except Exception as e: print("final commit failed", i, e, flush=True); time.sleep(5)


def _spend(job, t0, ng=1, note=""):
    s = time.time() - t0; rec = {"t": time.strftime("%FT%T"), "job": job, "gpu_s": round(s), "usd": round(s * (ng * RATE.get(GBASE, RATE["A100-80GB"]) + 0.15 / 3600 * ng), 3), "note": note}
    with open("/vol/home/oc/fable/modal-spend.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print("SPEND", json.dumps(rec), flush=True); return rec


def _run(cmd, cwd, log=None, env=None, check=True):
    print("+", cmd, flush=True); e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1); lf = open(log, "a") if log else None
    for line in p.stdout:
        sys.stdout.write(line); sys.stdout.flush()
        if lf: lf.write(line); lf.flush()
    rc = p.wait()
    if lf: lf.close()
    if check and rc != 0: raise RuntimeError("command failed rc=%d: %s" % (rc, cmd))
    return rc


COMMON = dict(image=image, volumes={"/vol": vol}, retries=modal.Retries(max_retries=4, backoff_coefficient=1.0, initial_delay=15.0), timeout=MAXS, max_containers=1)


@app.function(gpu=GPU, cpu=6.0 * NG, memory=32768 * NG, **COMMON)
def v05_train(ng: int, maxs: int, run: str, manifests: str, init: str, steps: int, synth_frac: float = 0.05, pool_frac: float = 0.0, span_w: float = 2.0, lexicon: str = "", eval_every: int = 300, dev_n: int = 600, bs: int = 4, accum: int = 8, lr: float = 1e-5, ckpt_sec: int = 900, hints: str = "", prompt_frac: float = 0.5, wrong_frac: float = 0.1, ext_frac: float = 0.0):
    """Train/resume work/<run>. A retry or a chained mrun re-enters here and resumes from work/<run>/last (saved every 15 min). TRAIN_DONE marks completion (then this is a no-op)."""
    _setup(); t0 = time.time(); W = "%s/work/%s" % (RT, run); M = "%s/manifests/%s" % (RT, manifests); os.makedirs(W, exist_ok=True); os.makedirs(RT + "/work/modal_logs", exist_ok=True)
    if os.path.exists(W + "/TRAIN_DONE"): print("already TRAIN_DONE", open(W + "/TRAIN_DONE").read()); return {"done": True}
    for f in ("main.jsonl", "dev.jsonl"): assert os.path.exists("%s/%s" % (M, f)), "missing manifest " + f
    resume = "--resume" if any(os.path.exists("%s/%s/state.json" % (W, d)) for d in ("last", "last_old", "last_tmp")) else ""
    cmd = "torchrun --standalone --nproc_per_node=%d /app/scripts/train_v06.py --work %s --init %s --main %s/main.jsonl --dev %s/dev.jsonl --steps %d --synth_frac %s --pool_frac %s --span_w %s --eval_every %d --dev_n %d --bs %d --accum %d --workers 5 --lr %s --deadline_s %d %s" % (
        ng, W, init, M, M, steps, synth_frac, pool_frac, span_w, eval_every, dev_n, bs, accum, lr, max(maxs - 900, int(maxs * 0.85)), resume)
    if hints: cmd += " --hints %s --prompt_frac %s --wrong_frac %s" % (hints, prompt_frac, wrong_frac)
    if ext_frac: cmd += " --ext_frac %s" % ext_frac
    for k in ("synth", "pool", "ext"):
        if os.path.exists("%s/%s.jsonl" % (M, k)): cmd += " --%s %s/%s.jsonl" % (k, M, k)
    if lexicon: cmd += " --lexicon " + lexicon
    with _Committer():
        _run(cmd, RT, RT + "/work/modal_logs/%s.log" % run, env={"CKPT_SEC": str(ckpt_sec)}); rec = _spend("v05_train_" + run, t0, ng, "steps=%d" % steps)
    return rec


@app.function(gpu=GPU, **COMMON)
def v05_eval(maxs: int, model: str, tag: str, consults: int = 0, windows: int = 0, fleurs_n: int = 100, parts: str = "consults,windows,fleurs", shard: str = "0/1", hints: str = "", guard: int = 1, max_new: int = 220):
    """Decode the frozen held-out set with MODEL (Volume path of a HF whisper dir). consults=0 means all 572; windows=0 means all English held-out windows (limit = first N windows). Output <RT>/out/modal/eval_<tag>/"""
    _setup(); t0 = time.time(); O = "%s/out/modal/eval_%s" % (RT, tag); os.makedirs(O, exist_ok=True); L = O + "/logs"; os.makedirs(L, exist_ok=True)
    assert os.path.exists(model + "/config.json"), "no model at " + model
    with _Committer():
        if "consults" in parts:   # same decoder as v0.4 J2 (30 s chunks, greedy, no language token) -> ft_tx format that tm2 reads
            _run("python -B /app/scripts/decode_consults_v06.py whisper %s %s/ft_tx --guard %d --max_new %d%s" % (model, O, guard, max_new, (" --hints " + hints) if hints else ""), V04, L + "/consults_%s.log" % shard.replace("/", "of"), env={"V3_W": V04 + "/v3/", "LIMIT": str(consults), "SHARD": shard})
        if "windows" in parts:    # English held-out windows, v0.5 decoder prefix (no language token) -> score_ctx.py / cer.py
            _run("python -B /app/scripts/decode_windows_v05.py %s %s/windows_a0.jsonl %s" % (model, O, windows or ""), WFT, L + "/windows.log")
        if "fleurs" in parts: _run("python -B /app/scripts/fleurs_wer.py %s %s/fleurs.json %d" % (model, O, fleurs_n), RT, L + "/fleurs.log")
        rec = _spend("v05_eval_" + tag, t0, 1, parts)
    return rec


@app.function(image=modal.Image.debian_slim(python_version="3.11").apt_install("libsndfile1").pip_install("soundfile", "numpy<2"), volumes={"/vol": vol}, timeout=MAXS, max_containers=1, cpu=16.0, memory=16384)
def v05_check(manifests: str, run: str, sample_old: float = 0.02, budget_s: int = 1080, scope: str = "all"):
    """CPU: open parts of manifests/<name>/{main,dev,synth}.jsonl with soundfile (info + read the slice the trainer reads). ALL parts of new sources (origin recover/synth/pool/heldout_teacher/rxfix, or /vol paths), a deterministic sample_old fraction of v0.4-era parts. Stops submitting after budget_s. Failures -> work/<run>/bad_parts.txt (path, error, size)"""
    import soundfile as sf, random, zlib
    from concurrent.futures import ThreadPoolExecutor
    _setup(); vol.reload(); M = "%s/manifests/%s" % (RT, manifests); parts = {}; newp = 0
    for fn in ("main.jsonl", "dev.jsonl", "synth.jsonl", "pool.jsonl"):
        if os.path.exists("%s/%s" % (M, fn)):
            for l in open("%s/%s" % (M, fn)):
                r = json.loads(l)
                if scope == "retx_pool" and not (r.get("retx") or fn == "pool.jsonl" or r.get("origin") in ("pool", "pool_dev")): continue
                new = scope == "retx_pool" or fn in ("synth.jsonl", "pool.jsonl") or r.get("origin") in ("recover", "recover_dev", "synth", "pool", "pool_dev", "heldout_teacher", "rxfix")
                for p in r["parts"]:
                    if new or p["path"].startswith("/vol/") or zlib.crc32(p["path"].encode()) % 10000 < sample_old * 10000:
                        if p["path"] not in parts: parts[p["path"]] = p; newp += bool(new)
    def chk(p):
        path = p["path"]
        try:
            sz = os.path.getsize(path)
            with sf.SoundFile(path) as f:
                sr = f.samplerate; want = p.get("t1", 0) - p.get("t0", 0)
                if p.get("ref") in ("consult", "slice") or (want > 0 and f.frames / sr > want + 2.0 and p.get("t0") is not None and p.get("ref") not in ("cut_wav", "cut_flac")):
                    f.seek(int(max(0, p["t0"]) * sr)); x = f.read(int(want * sr) + 1, dtype="float32")
                else: x = f.read(dtype="float32")
                if len(x) == 0: raise RuntimeError("zero samples read")
            return None
        except Exception as e:
            return (path, "%s: %s" % (type(e).__name__, str(e) or repr(e)), os.path.getsize(path) if os.path.exists(path) else -1)
    t0 = time.time()
    t_end = time.time() + budget_s; res = []; done = [0]
    def chk2(p):
        if time.time() > t_end: return "SKIP"
        done[0] += 1; return chk(p)
    _pl = list(parts.values()); random.Random(1).shuffle(_pl)   # uniform over sources, so a time-boxed run is a random sample
    with ThreadPoolExecutor(256) as ex: out = list(ex.map(chk2, _pl))
    skipped = sum(1 for r in out if r == "SKIP"); res = [r for r in out if r and r != "SKIP"]
    os.makedirs("%s/work/%s" % (RT, run), exist_ok=True)
    open("%s/work/%s/bad_parts.txt" % (RT, run), "w").write("".join("%s\t%s\t%d\n" % r for r in res)); vol.commit()
    print("CHECKED", len(parts) - skipped, "of", len(parts), "(new-source parts %d)" % newp, "SKIPPED_BY_TIMEBOX", skipped, "BAD", len(res), "s", round(time.time() - t0)); return {"checked": len(parts) - skipped, "bad": len(res), "skipped": skipped}


@app.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={"/vol": vol}, timeout=MAXS, max_containers=1)
def v05_ls(path: str):
    """CPU: list a Volume dir with sizes (cheap sanity check, no GPU)"""
    vol.reload(); return sorted((f, os.path.getsize(os.path.join(path, f))) for f in os.listdir("/vol" + path))


@app.local_entrypoint()
def main(job: str = "train", run: str = "dry", manifests: str = "dry", init: str = "", steps: int = 0, synth_frac: float = 0.05, pool_frac: float = 0.0, span_w: float = 2.0, lexicon: str = "", eval_every: int = 300,
         dev_n: int = 600, ckpt_sec: int = 900, model: str = "", tag: str = "", consults: int = 0, windows: int = 0, fleurs_n: int = 100, parts: str = "consults,windows,fleurs", shard: str = "0/1", path: str = "/home", hints: str = "", prompt_frac: float = 0.5, wrong_frac: float = 0.1, ext_frac: float = 0.0, guard: int = 1, max_new: int = 220):
    """started ONLY via guard/mrun.sh"""
    if job == "train": print(v05_train.remote(NG, MAXS, run, manifests, init, steps, synth_frac, pool_frac, span_w, lexicon, eval_every, dev_n, 4, 8, 1e-5, ckpt_sec, hints, prompt_frac, wrong_frac, ext_frac))
    elif job == "eval": print(v05_eval.remote(MAXS, model, tag, consults, windows, fleurs_n, parts, shard, hints, guard, max_new))
    elif job == "check": print(v05_check.remote(manifests, run, 0.02, 1080, parts if parts in ("all", "retx_pool") else "all"))
    elif job == "ls": print(v05_ls.remote(path))
    else: raise SystemExit("unknown job")
