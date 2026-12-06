"""Modal App "eta-stt-port": J1 (v0.2 decode+package), J2 (v0.4 whisper + conformer resume/train + decode), J3 (whisper decodes).
Design: one Volume "even-stt-data" mounted at /vol. /vol/home is the stand-in for t4's $HOME, and /home/eta -> /vol/home inside the container,
so every absolute path in the manifests (/home/eta/oc/fable/<tree>/...) and every ~/ path in the scripts works unchanged.
Outputs go to <tree>/out/modal/ on the Volume and are pulled back to the same layout on t4 by the drivers.
All functions: one GPU container (max_containers=1, never kept warm), checkpoints committed to the Volume <= every 15 min, retries re-enter and auto-resume.
"""
import os, sys, json, time, subprocess, threading
import modal

APP = "eta-stt-port"
app = modal.App(APP)
GPU = (os.environ.get("ETA_GPU", "A100-80GB") if os.environ.get("ETA_GPU") != "CPU" else None); MAXS = int(os.environ.get("ETA_MAX_S", "3600"))
vol = modal.Volume.from_name("eta-stt-data")

PIP = ["nemo_toolkit[asr]==2.2.1", "transformers==4.48.3", "accelerate==1.2.1", "onnxruntime==1.20.1", "onnx==1.17.0", "rapidfuzz", "soundfile",
       "librosa", "numpy<2", "omegaconf==2.3.0", "hydra-core==1.3.2", "sentencepiece", "jiwer", "protobuf", "safetensors"]
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("build-essential", "ffmpeg", "libsndfile1", "git")
         .pip_install("torch==2.5.1", "torchaudio==2.5.1", extra_index_url="https://download.pytorch.org/whl/cu124")
         .pip_install(*PIP))

# list price USD/s (modal.com/pricing, UNVERIFIED against the invoice); CPU+RAM of a GPU container adds ~USD 0.15/h, included below
RATE = {"A100-80GB": 2.69 / 3600, "A100-40GB": 2.19 / 3600, "H100": 4.29 / 3600, "L40S": 1.99 / 3600, "L4": 0.74 / 3600, "T4": 0.54 / 3600}
EXTRA_PER_S = 0.15 / 3600

TREE = {"v3": "sttft-v3-20261205", "v04": "unified-v04-20261206", "wft": "whisperft-20261206", "ctx": "whisperft-ctx-20261206"}
FABLE = "/home/eta/oc/fable"


def _setup():
    os.makedirs("/vol/home", exist_ok=True)
    if not os.path.exists("/home/eta"):
        os.symlink("/vol/home", "/home/eta")
    os.environ.update(HOME="/home/eta", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", LC_ALL="C.UTF-8", TOKENIZERS_PARALLELISM="false",
                      HF_HOME="/home/eta/.cache/huggingface", PYTHONUNBUFFERED="1")


class _Committer:
    """background vol.commit() every `every` s so checkpoints survive preemption; final commit on exit"""
    def __init__(self, every=240):
        self.stop = threading.Event(); self.every = every
        self.t = threading.Thread(target=self._run, daemon=True)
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


def _spend(job, gpu, t0, note=""):
    s = time.time() - t0; usd = s * (RATE[gpu] + EXTRA_PER_S)
    rec = {"t": time.strftime("%FT%T"), "job": job, "gpu": gpu, "gpu_s": round(s), "usd": round(usd, 3), "note": note}
    with open("/vol/home/oc/fable/modal-spend.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print("SPEND", json.dumps(rec), flush=True)
    return rec


def _run(cmd, cwd, log=None, env=None, check=True):
    """run a shell command, stream output to Modal logs and (optionally) a log file on the Volume"""
    print("+", cmd, flush=True)
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lf = open(log, "a") if log else None
    for line in p.stdout:
        sys.stdout.write(line); sys.stdout.flush()
        if lf: lf.write(line); lf.flush()
    rc = p.wait()
    if lf: lf.close()
    if check and rc != 0: raise RuntimeError("command failed rc=%d: %s" % (rc, cmd))
    return rc


def _status(tree, name, **kw):
    d = "%s/%s/out/modal/status" % (FABLE, tree); os.makedirs(d, exist_ok=True)
    kw["t"] = time.strftime("%FT%T"); json.dump(kw, open("%s/%s.json" % (d, name), "w"))


RETRY = modal.Retries(max_retries=4, backoff_coefficient=1.0, initial_delay=15.0)
COMMON = dict(image=image, volumes={"/vol": vol}, retries=RETRY, timeout=MAXS, max_containers=1)


# ------------------------------------------------------------------ J1: v0.2 decode + package (s18, s19)
@app.function(gpu=GPU, **COMMON)
def j1_v02(limit: int = 0, tag: str = "full"):
    """limit>0 = dry run (decode first N consults, package with n_real 6). Outputs: sttft-v3/out/modal/{ft_tx_v02[_dry],pkg[_dry]}"""
    _setup(); t0 = time.time(); R = "%s/%s" % (FABLE, TREE["v3"]); L = R + "/out/modal/logs"; os.makedirs(L, exist_ok=True)
    sfx = "_dry" if limit else ""
    with _Committer():
        _status(TREE["v3"], "j1" + sfx, state="running", tag=tag)
        for f in ("work/winner.pt", "work/rnnt_best.pt"):
            assert os.path.exists("%s/%s" % (R, f)), "missing on Volume: " + f
        dec = "python -B scripts/decode_v02.py --enc work/winner.pt --heads work/rnnt_best.pt --mode both --out out/modal/ft_tx_v02%s --audio data/decode_audio --segs data/decode_segs.jsonl %s" % (sfx, ("--limit %d" % limit) if limit else "")
        _run(dec, R, L + "/decode%s.log" % sfx)
        _run("python -B scripts/package_v02.py --enc work/winner.pt --heads work/rnnt_best.pt --base_dir data/base --out out/modal/pkg%s --dev data/dev.jsonl --assets data/base "
             "--readme scripts/README_V02.md --n_real 6 --meta '{\"date\":\"%s\",\"version\":\"v0.2\",\"built_on\":\"modal\"}'" % (sfx, time.strftime("%F")), R, L + "/package%s.log" % sfx)
        rec = _spend("j1" + sfx, GPU, t0)
        _status(TREE["v3"], "j1" + sfx, state="done", tag=tag, spend=rec)
    return rec


# ------------------------------------------------------------------ J2: v0.4 whisper then conformer, decode
def _v04(R):
    for f in ("scripts/train_whisper_m.py", "scripts/train_conformer_m.py", "scripts/decode_heldout_m.py"):
        assert os.path.exists("%s/%s" % (R, f)), "patched script missing: " + f


@app.function(gpu=GPU, **COMMON)
def j2_whisper(dry: bool = False):
    """Resume work/whisper (last/state.json) to the end of its plan; --resume is added automatically when last/ exists. dry = 20 steps in work_dry/whisper"""
    _setup(); t0 = time.time(); R = "%s/%s" % (FABLE, TREE["v04"]); _v04(R)
    W = "work_dry/whisper" if dry else "work/whisper"; L = R + "/work/modal_logs"; os.makedirs(L, exist_ok=True)
    with _Committer():
        _status(TREE["v04"], "j2_whisper" + ("_dry" if dry else ""), state="running")
        if dry and not os.path.exists("%s/%s/last/state.json" % (R, W)) and os.path.exists(R + "/work/whisper/last"):
            # dry run starts from the real pulled last/ checkpoint (real model, real weights), in a scratch dir
            os.makedirs("%s/%s" % (R, W), exist_ok=True); _run("cp -r work/whisper/last %s/last" % W, R)
        resume = "--resume" if os.path.exists("%s/%s/last/state.json" % (R, W)) else ""
        extra = ""
        if dry:
            st = json.load(open("%s/%s/last/state.json" % (R, W)))["step"] if resume else 0
            extra = "--max_steps %d --dev_n 32 --eval_frac 0.5" % (st + 20)
        _run("python -B scripts/train_whisper_m.py --work %s --model openai/whisper-large-v3 --bs 4 --accum 8 %s %s" % (W, resume, extra), R, L + "/whisper%s.log" % ("_dry" if dry else ""))
        rec = _spend("j2_whisper" + ("_dry" if dry else ""), GPU, t0)
        _status(TREE["v04"], "j2_whisper" + ("_dry" if dry else ""), state="done", spend=rec)
    return rec


@app.function(gpu=GPU, **COMMON)
def j2_conformer(dry: bool = False):
    _setup(); t0 = time.time(); R = "%s/%s" % (FABLE, TREE["v04"]); _v04(R)
    W = "work_dry/conformer" if dry else "work/conformer"; L = R + "/work/modal_logs"; os.makedirs(L, exist_ok=True)
    with _Committer():
        _status(TREE["v04"], "j2_conformer" + ("_dry" if dry else ""), state="running")
        resume = "--resume" if os.path.exists("%s/%s/ckpt/last.pt" % (R, W)) else ""
        extra = "--max_steps 20 --dev_n 32 --eval_frac 0.5" if dry else ""
        _run("python -B scripts/train_conformer_m.py --work %s --base v3/data/base/base_ctc.pt --lr 5e-5 --epochs 3 --max_sec 300 --accum 3 %s %s" % (W, resume, extra), R, L + "/conformer%s.log" % ("_dry" if dry else ""),
             env={"V3_W": R + "/v3/"})
        rec = _spend("j2_conformer" + ("_dry" if dry else ""), GPU, t0)
        _status(TREE["v04"], "j2_conformer" + ("_dry" if dry else ""), state="done", spend=rec)
    return rec


@app.function(gpu=GPU, **COMMON)
def j2_decode(which: str, dry: bool = False):
    """which = whisper|conformer. Decodes heldout_572 (dry: LIMIT=3 consults) into out/modal/ft_tx[_dry]/v04_<which>"""
    _setup(); t0 = time.time(); R = "%s/%s" % (FABLE, TREE["v04"]); _v04(R); L = R + "/work/modal_logs"; os.makedirs(L, exist_ok=True)
    W = "work_dry" if dry else "work"
    model = "%s/whisper/%s" % (W, "last" if dry else "best") if which == "whisper" else "%s/conformer/ckpt/%s" % (W, "last.pt" if dry else "best.pt")
    if dry and which == "conformer":   # last.pt holds {'model':..}; the decoder wants a bare state dict
        _run("python -B -c \"import torch;c=torch.load('%s/conformer/ckpt/last.pt',map_location='cpu');torch.save(c['model'],'%s/conformer/ckpt/last_sd.pt')\"" % (W, W), R); model = "%s/conformer/ckpt/last_sd.pt" % W
    with _Committer():
        out = "out/modal/ft_tx%s/v04_%s" % ("_dry" if dry else "", which)
        _run("python -B scripts/decode_heldout_m.py %s %s %s" % (which, model, out), R, L + "/decode_%s%s.log" % (which, "_dry" if dry else ""),
             env={"V3_W": R + "/v3/", "LIMIT": "3" if dry else "0"})
        rec = _spend("j2_decode_%s%s" % (which, "_dry" if dry else ""), GPU, t0)
        _status(TREE["v04"], "j2_decode_%s%s" % (which, "_dry" if dry else ""), state="done", spend=rec)
    return rec


# ------------------------------------------------------------------ J3: whisper decodes (lever A: ft_a2, base_a1 ; lever B: b_a0, b_a1)
@app.function(gpu=GPU, **COMMON)
def j3_decodes(jobs: str = "a2,base_a1,b_a0,b_a1", limit: int = 0, dbs: int = 48):
    """decode_prompt.py from whisperft-ctx scripts. limit>0 = dry (first N windows, outputs *_dry). Outputs: whisperft-ctx/out/modal/<name>.jsonl"""
    _setup(); t0 = time.time(); C = "%s/%s" % (FABLE, TREE["ctx"]); W = "%s/%s" % (FABLE, TREE["wft"]); sfx = "_dry" if limit else ""
    L = C + "/out/modal/logs"; os.makedirs(L, exist_ok=True); os.makedirs(C + "/out/modal", exist_ok=True)
    FT = "work/best_fp16"; LB = "%s/out/lever_b/model_best_fp16" % C; TURBO = "openai/whisper-large-v3-turbo"; PJ = "%s/out/prompts.json" % C
    # (name, model, prompt mode, output)
    spec = {"a2": (FT, "a2", "ft_a2"), "base_a1": (TURBO, "a1", "base_a1"), "b_a0": (LB, "a0", "b_a0"), "b_a1": (LB, "a1", "b_a1")}
    with _Committer():
        _status(TREE["ctx"], "j3" + sfx, state="running", jobs=jobs)
        for j in jobs.split(","):
            m, mode, name = spec[j]; out = "%s/out/modal/%s%s.jsonl" % (C, name, sfx)
            _run("python -B %s/scripts/decode_prompt.py %s data/heldout_eval.jsonl data/audio_ho %s %s %s %d %s" % (C, m, PJ, mode, out, dbs, limit or ""), W, L + "/%s%s.log" % (name, sfx))
            print("JOB_OK", j, flush=True)
        rec = _spend("j3" + sfx, GPU, t0, jobs)
        _status(TREE["ctx"], "j3" + sfx, state="done", jobs=jobs, spend=rec)
    return rec


# ------------------------------------------------------------------ utilities (CPU only, cheap)
@app.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={"/vol": vol}, timeout=MAXS, max_containers=1, retries=2)
def manifest(prefix: str, out_name: str):
    """md5 manifest of every file under /vol/<prefix> (file count + bytes + md5), written to /vol/home/oc/fable/modal-manifests/<out_name>.tsv"""
    import hashlib
    vol.reload(); root = "/vol/" + prefix.strip("/"); rows = []
    for dp, dn, fn in os.walk(root):
        for f in sorted(fn):
            p = os.path.join(dp, f); h = hashlib.md5()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
            rows.append("%s\t%d\t%s" % (os.path.relpath(p, root), os.path.getsize(p), h.hexdigest()))
    os.makedirs("/vol/home/oc/fable/modal-manifests", exist_ok=True)
    open("/vol/home/oc/fable/modal-manifests/%s.tsv" % out_name, "w").write("\n".join(rows) + "\n"); vol.commit()
    return len(rows)


@app.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={"/vol": vol}, timeout=MAXS, max_containers=1)
def untar(tar_path: str, dest: str):
    """extract /vol/<tar_path> into /vol/<dest> (used for the 92k small audio files: upload one tar, extract here)"""
    vol.reload(); os.makedirs("/vol/" + dest, exist_ok=True)
    subprocess.run(["tar", "-xf", "/vol/" + tar_path, "-C", "/vol/" + dest], check=True); vol.commit()
    return sum(len(f) for _, _, f in os.walk("/vol/" + dest))


@app.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={"/vol": vol}, timeout=MAXS, max_containers=1)
def links():
    """v0.4 tree: v3/ is a copy of the sttft-v3 scripts + base on the VM; on the Volume it is symlinks to the same files (no second 2.3 GB copy)"""
    vol.reload(); R = "/vol/home/oc/fable/" + TREE["v04"]; S = "/vol/home/oc/fable/" + TREE["v3"]
    os.makedirs(R + "/v3/data/hfsnap/assets", exist_ok=True)
    for src, dst in ((S + "/scripts", R + "/v3/scripts"), (S + "/data/base", R + "/v3/data/base")):
        if os.path.lexists(dst): os.remove(dst)
        os.symlink(src.replace("/vol/home", "/home/eta"), dst)
    import glob
    for f in glob.glob("/vol/home/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*/assets/preprocessor.ts"):
        d = R + "/v3/data/hfsnap/assets/preprocessor.ts"
        if not os.path.lexists(d): os.symlink(f.replace("/vol/home", "/home/eta"), d)
    vol.commit(); return sorted(os.listdir(R + "/v3"))


@app.local_entrypoint()
def main(job: str = "j1", limit: int = 0, which: str = "", prefix: str = "", out: str = "", tar: str = "", dest: str = ""):
    """started ONLY via guard/mrun.sh. job = j1|j3|j2w|j2c|j2d|manifest|untar ; limit>0 or --limit 1 = dry run"""
    dry = bool(limit)
    if job == "j1": print(j1_v02.remote(limit=limit))
    elif job == "j3": print(j3_decodes.remote(limit=limit))
    elif job == "j2w": print(j2_whisper.remote(dry=dry))
    elif job == "j2c": print(j2_conformer.remote(dry=dry))
    elif job == "j2d": print(j2_decode.remote(which=which, dry=dry))
    elif job == "manifest": print(manifest.remote(prefix, out))
    elif job == "links": print(links.remote())
    elif job == "untar": print(untar.remote(tar, dest))
    else: raise SystemExit("unknown job")
