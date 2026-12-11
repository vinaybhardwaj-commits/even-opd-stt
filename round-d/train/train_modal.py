"""Round D training on Modal (Ale's workspace): app grokbot-round-d-train. torchrun train_rd.py on A100-80GB:4 (same shape as v0.6 C1).
Reads audio/init weights from eta-stt-data (read-only), manifests + work dirs on the private volume grokbot-round-d.
Resumable: a timeout/preemption restarts with --resume from /rd/work/<run>/last.
usage: modal run --detach train/train_modal.py --run D-a --manifests /rd/manifests/round-d/D-a [--steps 4000] [--init ...]"""
import modal, os, subprocess, time
app = modal.App("grokbot-round-d-train")
eta = modal.Volume.from_name("eta-stt-data"); rd = modal.Volume.from_name("grokbot-round-d")
img = (modal.Image.debian_slim(python_version="3.11").apt_install("libsndfile1")
       .pip_install("torch==2.5.1", "torchaudio==2.5.1", extra_index_url="https://download.pytorch.org/whl/cu124")
       .pip_install("torch==2.5.1", "torchaudio==2.5.1", "transformers==4.46.3", "soundfile", "numpy<2", "scipy", "rapidfuzz", "accelerate==1.1.1", extra_index_url="https://download.pytorch.org/whl/cu124")
       .add_local_file(os.path.join(os.path.dirname(__file__), "train_rd.py"), "/app/train_rd.py"))
C1 = "/vol/home/oc/fable/v05-20261206/recipe/work/v06C1prod/best"

@app.function(image=img, gpu="A100-80GB:4", cpu=24, memory=4 * 32768, timeout=6 * 3600, volumes={"/vol": eta.read_only(), "/rd": rd},
              retries=modal.Retries(max_retries=3, initial_delay=15.0, backoff_coefficient=1.0))
def train(run: str, manifests: str, steps: int, init: str, lr: float, ext_frac: float, eval_every: int, extra: str = "", ngpu: int = 4):
    work = f"/rd/work/{run}"; os.makedirs(work, exist_ok=True)
    stop = {"x": False}
    import threading
    def committer():
        while not stop["x"]:
            time.sleep(300)
            try: rd.commit()
            except Exception: pass
    threading.Thread(target=committer, daemon=True).start()
    cmd = (f"torchrun --standalone --nproc_per_node={ngpu} /app/train_rd.py --work {work} --init {init} --main {manifests}/main.jsonl --dev {manifests}/dev.jsonl "
           f"--synth {manifests}/synth.jsonl --synth_frac 0.05 --ext {manifests}/ext.jsonl --ext_frac {ext_frac} --steps {steps} --eval_every {eval_every} "
           f"--dev_n 600 --bs 4 --accum 8 --workers 5 --lr {lr} --span_w 1.0 --lang_token 1 --aug 1 --deadline_s {5.6 * 3600:.0f} --resume {extra}")
    env = dict(os.environ, CKPT_SEC="900", OMP_NUM_THREADS="4")
    r = subprocess.run(cmd, shell=True, env=env)
    stop["x"] = True; rd.commit()
    done = os.path.exists(work + "/TRAIN_DONE")
    if r.returncode != 0 and not done: raise RuntimeError(f"train exit {r.returncode}")
    return {"run": run, "done": done}

@app.local_entrypoint()
def main(run: str, manifests: str, steps: int = 4000, init: str = C1, lr: float = 5e-6, ext_frac: float = 0.12, eval_every: int = 500, extra: str = "", gpu: str = "", ngpu: int = 4):
    fn = train.with_options(gpu=gpu) if gpu else train   # e.g. --gpu H100:2 --ngpu 2 when A100x4 has no capacity (global batch is world-size independent)
    for k in range(4):   # chain past the 5.6 h deadline if needed
        r = fn.remote(run, manifests, steps, init, lr, ext_frac, eval_every, extra, ngpu); print(r)
        if r.get("done"): break

@app.function(image=img, gpu="A100-80GB", cpu=8, memory=65536, timeout=1800, volumes={"/vol": eta.read_only(), "/rd": rd})
def smoke(manifests: str, init: str = C1):
    import shutil; work = "/rd/work/smoke"; shutil.rmtree(work, ignore_errors=True)
    cmd = (f"python /app/train_rd.py --work {work} --init {init} --main {manifests}/main.jsonl --dev {manifests}/dev.jsonl --synth {manifests}/synth.jsonl "
           f"--synth_frac 0.05 --ext {manifests}/ext.jsonl --ext_frac 0.12 --steps 4 --eval_every 4 --dev_n 16 --bs 4 --accum 2 --workers 4 --lr 5e-6 --span_w 1.0 --lang_token 1 --aug 1")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); print(r.stdout[-4000:]); print(r.stderr[-3000:])
    shutil.rmtree(work, ignore_errors=True); rd.commit(); return r.returncode

@app.function(image=img, cpu=8, memory=65536, timeout=3600, volumes={"/vol": eta.read_only(), "/rd": rd})
def build_dc_init(teacher: str, out: str = "/rd/models/dc-init"):
    """D-c student init = Round D teacher encoder + openai/whisper-large-v3-turbo 4-layer decoder (public weights, no token)."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    S = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float32)
    T = WhisperForConditionalGeneration.from_pretrained(teacher, torch_dtype=torch.float32)
    miss = S.model.encoder.load_state_dict(T.model.encoder.state_dict(), strict=True)
    S.config.forced_decoder_ids = None; S.generation_config.forced_decoder_ids = None
    S.save_pretrained(out); WhisperProcessor.from_pretrained(teacher).save_pretrained(out); rd.commit()
    return {"out": out, "enc_load": str(miss), "dec_layers": S.config.decoder_layers}
