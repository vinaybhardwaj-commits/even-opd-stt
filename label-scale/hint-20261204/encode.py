"""Run the IndicConformer-600M ONNX encoder + CTC head (CPU) once per consult and cache per-window CTC log-probs (257 per-language tokens, blank=256).
Windows: 30 s + 0.5 s overlap, same as the production indic_server.py. Usage: encode.py [uid ...]  (default: all consults in consults.json). Resumable."""
import sys, os, json, time, glob, subprocess, importlib
sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, soundfile as sf
WORK = os.path.expanduser("~/oc/fable/hint-20261204")
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*"))[0]
sys.path.insert(0, SNAP)
mo = importlib.import_module("model_onnx")
SR, WIN, OVL = 16000, 30.0, 0.5
def load_model():
    cfg = mo.IndicASRConfig(ts_folder=SNAP, BLANK_ID=256, RNNT_MAX_SYMBOLS=10, PRED_RNN_LAYERS=2, PRED_RNN_HIDDEN_DIM=640, SOS=256)
    m = mo.IndicASRModel(cfg); m.eval(); return m
def to_wav(clip, out):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-ac", "1", "-ar", str(SR), "-f", "wav", out], capture_output=True, timeout=600)
    if r.returncode: raise RuntimeError(r.stderr.decode()[:300])
def main():
    cons = json.load(open(WORK + "/" + os.environ.get("CONSULTS", "consults.json")))
    want = set(sys.argv[1:]); m = load_model(); torch.set_num_threads(4)
    for c in cons:
        u = c["uid"]
        if want and u not in want: continue
        outp = f"{WORK}/ctc/{u}.npz"
        if os.path.exists(outp): continue
        t0 = time.time(); wp = f"{WORK}/tmp/{u}.wav"; to_wav(c["clip"], wp)
        data, sr = sf.read(wp, dtype="float32"); os.unlink(wp)
        if data.ndim > 1: data = data.mean(1)
        lang = c["lang"]; mask = m.language_masks[lang]; arrs = {}; starts = []; start = 0.0; dur = len(data) / SR; k = 0
        while start < dur:
            seg = data[int(start * SR): int((start + WIN + OVL) * SR)]
            if len(seg) < SR * 0.3: break
            with torch.no_grad():
                enc, lens = m.encode(torch.from_numpy(seg).unsqueeze(0))
                lp = m.models["ctc_decoder"].run(["logprobs"], {"encoder_output": enc})[0]
            lp = torch.from_numpy(lp[:, :, mask]).log_softmax(-1)[0].numpy().astype(np.float16)
            arrs[f"w{k}"] = lp; starts.append(start); k += 1; start += WIN
        np.savez_compressed(outp + ".tmp.npz", starts=np.array(starts), **arrs); os.rename(outp + ".tmp.npz", outp)
        print(u, lang, f"dur {dur:.0f}s windows {k} took {time.time()-t0:.0f}s", flush=True)
main()
