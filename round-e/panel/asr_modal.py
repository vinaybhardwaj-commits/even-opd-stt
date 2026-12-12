"""Round E open-model panel members on Modal (private volumes only; no HF token in Modal - all weights public/ungated or
copied from the private grokbot-round-d volume). Same chunking for every member: clips <= 30 s run whole; longer clips are cut
at the quietest 100 ms frame between 9 and 15 s (the Round D w15 rule; Kannada/Telugu token density).
Members: wl3 (Whisper large-v3, CT2 fp16), db (Round D D-b ckpt_1500 CT2 fp16), indic (IndicConformer-600M RNNT),
qwen (Qwen3-ASR-1.7B; en/hi only), omni (Meta omniASR_LLM_7B).
Inputs: /re/<items>.jsonl rows {"id","wav" (path under /re or /rd),"lang"}. Output /re/out/<set>_<member>.jsonl.
usage: modal run panel/asr_modal.py --items pilot/items_m.jsonl --set NAME --members wl3,db,indic,qwen,omni"""
import modal, os, json
app = modal.App("grokbot-round-e-asr")
vol = modal.Volume.from_name("grokbot-round-e", create_if_missing=True)
rdv = modal.Volume.from_name("grokbot-round-d").read_only()
dvol = modal.Volume.from_name("grokbot-round-e-data", create_if_missing=True)
V = {"/re": vol, "/rd": rdv, "/data": dvol}
base = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libsndfile1", "git")
img_ct2 = base.pip_install("faster-whisper==1.1.1", "ctranslate2==4.5.0", "soundfile", "numpy<2", "huggingface_hub", "requests").env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"}).pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*")
img_indic = (base.pip_install("torch==2.6.0", "torchaudio==2.6.0", index_url="https://download.pytorch.org/whl/cpu")
             .pip_install("transformers==4.46.3", "onnxruntime==1.20.1", "numpy<2", "soundfile", "huggingface_hub"))
img_qwen = base.pip_install("qwen-asr", "soundfile", "numpy<2")
img_omni = (base.pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
            .pip_install("fairseq2n", extra_index_url="https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cu128")
            .pip_install("omnilingual-asr", "soundfile", extra_index_url="https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cu128").pip_install("numpy>=2"))
img_parrot = (base.pip_install("torch==2.6.0", "torchaudio==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
              .pip_install("transformers==4.53.1", "accelerate", "safetensors", "huggingface_hub", "librosa", "soundfile", "numpy<2", "sentencepiece"))
SR = 16000
SH = {}

def cuts(x, lo_s=9.0, hi_s=15.0, whole_s=30.0):
    import numpy as np
    n = len(x)
    if n <= whole_s * SR: return [(0, n)]
    out, s, f = [], 0, int(0.1 * SR)
    while n - s > hi_s * SR:
        lo, hi = s + int(lo_s * SR), s + int(hi_s * SR)
        e = [float(np.sqrt(np.mean(x[i:i + f] ** 2))) for i in range(lo, hi - f, f)]
        c = lo + int(np.argmin(e)) * f + f // 2; out.append((s, c)); s = c
    out.append((s, n)); return out

def load(p):
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    assert sr == SR, (p, sr); return x

def todo(items, out, shard=0, nsh=1):
    rows = [json.loads(l) for i, l in enumerate(open("/re/" + items)) if i % nsh == shard]
    done = set()
    if os.path.exists(out):
        for l in open(out):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    return [r for r in rows if r["id"] not in done]

def runloop(items, setname, member, fn, langs=None):
    import time
    shard, nsh = SH.get("k", 0), SH.get("n", 1)
    os.makedirs("/re/out", exist_ok=True); out = f"/re/out/{setname}_{member}.jsonl" if nsh == 1 else f"/re/out/{setname}_{member}_s{shard}.jsonl"; n = 0; t0 = time.time(); aud = 0.0
    with open(out, "a") as fo:
        for r in todo(items, out, shard, nsh):
            if langs and r["lang"] not in langs: continue
            x = load(r["wav"]); aud += len(x) / SR
            parts = [fn(x[a:b], r["lang"]) for a, b in cuts(x) if b - a >= int(0.3 * SR)]
            fo.write(json.dumps({"id": r["id"], "text": " ".join(p.strip() for p in parts if p and p.strip())}, ensure_ascii=False) + "\n"); n += 1
            if n % 25 == 0: fo.flush(); vol.commit(); print(member, n, flush=True)
    vol.commit(); return {"member": member, "n": n, "audio_s": round(aud), "wall_s": round(time.time() - t0)}

@app.function(image=img_ct2, volumes=V, gpu="L40S", timeout=3 * 3600, scaledown_window=60)
def ct2(items, setname, member):
    from faster_whisper import WhisperModel
    path = {"wl3": "Systran/faster-whisper-large-v3", "db": "/rd/export/round-d-D-b-ckpt1500-ct2-fp16", "v06": "/rd/models/v06-ct2"}[member]
    m = WhisperModel(path, device="cuda", compute_type="float16", download_root="/re/hf")
    def fn(x, lang):
        segs, _ = m.transcribe(x, language=None if member == "v06" else lang, beam_size=5, repetition_penalty=1.15, condition_on_previous_text=False, vad_filter=False, without_timestamps=True)
        return " ".join(s.text for s in segs)
    return runloop(items, setname, member, fn)

@app.function(image=img_indic, volumes=V, cpu=16, memory=16384, timeout=3 * 3600, scaledown_window=60)
def indic(items, setname, member="indic", shard=0, nsh=1):
    SH.update(k=shard, n=nsh)
    import sys, torch
    os.environ["HF_HUB_OFFLINE"] = "1"; M = "/rd/models/indic-conformer-600m"; sys.path.insert(0, M)
    import model_onnx
    cfg = model_onnx.IndicASRConfig.from_pretrained(M); cfg.ts_folder = M
    model = model_onnx.IndicASRModel(cfg); torch.set_num_threads(16)
    def fn(x, lang):
        out = []
        for a, b in cuts(x, 5.0, 8.0, 8.0):   # RNNT 8 s chunks (Round D chunk test)
            with torch.no_grad(): out.append(str(model(torch.from_numpy(x[a:b]).unsqueeze(0), lang, "rnnt")).strip())
        return " ".join(out)
    return runloop(items, setname, member, fn, langs={"hi", "kn", "te"})

@app.function(image=img_qwen, volumes=V, gpu="L40S", timeout=3 * 3600, scaledown_window=60)
def qwen(items, setname, member="qwen"):
    import torch
    os.environ["HF_HOME"] = "/re/hf"
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=512)
    LN = {"en": "English", "hi": "Hindi"}
    def fn(x, lang):
        r = m.transcribe(audio=[(x, SR)], language=LN.get(lang))
        return r[0].text
    return runloop(items, setname, member, fn, langs={"en", "hi"})

@app.function(image=img_omni, volumes=V, gpu="L40S", timeout=3 * 3600, scaledown_window=60)
def omni(items, setname, member="omni"):
    import soundfile as sf, tempfile
    os.environ["FAIRSEQ2_CACHE_DIR"] = "/re/fs2"; os.environ["HF_HOME"] = "/re/hf"
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    p = ASRInferencePipeline(model_card="omniASR_LLM_7B")
    LC = {"en": "eng_Latn", "hi": "hin_Deva", "kn": "kan_Knda", "te": "tel_Telu"}
    def fn(x, lang):
        with tempfile.NamedTemporaryFile(suffix=".wav") as t:
            sf.write(t.name, x, SR); return p.transcribe([t.name], lang=[LC[lang]], batch_size=1)[0]
    return runloop(items, setname, member, fn)

@app.function(image=img_parrot, volumes=V, gpu="L40S", timeout=3 * 3600, scaledown_window=60)
def parrot(items, setname, member="parrot"):
    import torch
    os.environ["HF_HOME"] = "/re/hf"
    from transformers import AutoModel
    m = AutoModel.from_pretrained("ekacare/parrotlet-a-2.5-pro", trust_remote_code=True)
    def fn(x, lang):
        out = []
        for a, b in cuts(x, 18.0, 28.0, 29.5):   # model truncates >30 s silently
            out.append(m.transcribe(x[a:b], SR, max_new_tokens=448, repetition_penalty=1.15))
        return " ".join(out)
    return runloop(items, setname, member, fn)

@app.function(image=img_parrot, volumes=V, gpu="L40S", timeout=4 * 3600, scaledown_window=60)
def parrotb(items, setname, member="parrot", shard=0, nsh=1, bs=24):
    """Batched Parrotlet: every 30 s Whisper feature window has the same length, so segments batch with no padding."""
    import torch, time
    os.environ["HF_HOME"] = "/re/hf"
    from transformers import AutoModel
    m = AutoModel.from_pretrained("ekacare/parrotlet-a-2.5-pro", trust_remote_code=True)
    ids = torch.tensor(m.tokenizer(m.get_prompt(), add_special_tokens=False)["input_ids"])
    pos = ids.tolist().index(m.tokenizer.convert_tokens_to_ids(m.audio_token)); ie = m.decoder.get_input_embeddings()(ids.unsqueeze(0).to("cuda"))
    def bt(xs):
        f = m.processor.feature_extractor([m.preprocess_audio(x, SR) for x in xs], sampling_rate=m.sampling_rate, return_tensors="pt").input_features.to("cuda")
        with torch.no_grad():
            pa = m.projector(m.encoder(f).last_hidden_state).to(ie.dtype)
            n = len(xs); comb = torch.cat([ie[:, :pos].expand(n, -1, -1), pa, ie[:, pos + 1:].expand(n, -1, -1)], 1)
            o = m.decoder.generate(inputs_embeds=comb, attention_mask=torch.ones(comb.shape[:2], dtype=torch.long, device="cuda"), max_new_tokens=448,
                                   do_sample=False, repetition_penalty=1.15, pad_token_id=m.tokenizer.pad_token_id, eos_token_id=m.tokenizer.eos_token_id)
        return [m.tokenizer.decode(z, skip_special_tokens=True).strip() for z in o]
    os.makedirs("/re/out", exist_ok=True); out = f"/re/out/{setname}_{member}.jsonl" if nsh == 1 else f"/re/out/{setname}_{member}_s{shard}.jsonl"; t0 = time.time(); aud = 0.0; n = 0
    todo_rows = todo(items, out, shard, nsh)
    with open(out, "a") as fo:
        for g in range(0, len(todo_rows), 12):
            grp = todo_rows[g:g + 12]; segs = []
            for r in grp:
                try: x = load(r["wav"])
                except Exception: continue
                aud += len(x) / SR
                for a, b in cuts(x, 18.0, 28.0, 29.5):
                    if b - a >= int(0.3 * SR): segs.append((r["id"], x[a:b]))
            txt = []
            for k in range(0, len(segs), bs): txt += bt([z for _, z in segs[k:k + bs]])
            res = {}
            for (i, _), t in zip(segs, txt): res.setdefault(i, []).append(t)
            for r in grp:
                fo.write(json.dumps({"id": r["id"], "text": " ".join(t for t in res.get(r["id"], []) if t)}, ensure_ascii=False) + "\n"); n += 1
            fo.flush(); vol.commit()
    vol.commit(); return {"member": member, "n": n, "audio_s": round(aud), "wall_s": round(time.time() - t0)}

FN = {"parrot": parrot, "parrotb": parrotb, "wl3": ct2, "db": ct2, "v06": ct2, "indic": indic, "qwen": qwen, "omni": omni}

@app.local_entrypoint()
def main(items: str, set: str, members: str = "wl3,db,indic,qwen,omni", shards: str = ""):
    NS = dict(kv.split("=") for kv in shards.split(",") if kv)
    calls = []
    for m in members.split(","):
        n = int(NS.get(m, 1))
        if n == 1: calls.append((m, FN[m].spawn(items, set, "parrot" if m == "parrotb" else m)))
        else: calls += [(f"{m}/{k}", FN[m].spawn(items, set, "parrot" if m == "parrotb" else m, k, n)) for k in range(n)]
    for m, c in calls:
        try: print("RESULT", json.dumps(c.get()), flush=True)
        except Exception as e: print("FAIL", m, type(e).__name__, str(e)[:300], flush=True)
