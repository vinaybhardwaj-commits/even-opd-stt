"""Even OPD STT v0.6 - OpenAI-compatible transcription server (benchmark / shadow use only).

Research preview: NOT cleared for patient care, internal to Even only, NOT wired into live Scribe/ETA.

Two decoder configs, chosen per request (form field `config`) or by default (env STT_CONFIG, default "w1"):

legacy  - the original Mini endpoint (11 Dec 2026 morning): mirrors model/decode_v06.py (greedy, max_new_tokens=220,
          compression-ratio retry at T=0.2, loop-guard collapse, optional <|startofprev|> drug-list prompt),
          15-20 s windows cut at the quietest 100 ms frame.
w1      - Round D week-1 shadow config (torture report "Quick wins"):
          * ~28-30 s windows (cut at the quietest 100 ms frame in [W1_MIN, W1_MAX], default 24-28 s so a window fits
            Saaras' 29 s sync limit), max_new_tokens=440; the 15-20 s windows are gone
          * Silero VAD gate: a window with < VAD_MIN_SPEECH s of speech is skipped (empty text, engine=vad_skip)
          * no doctor-hint prompt (the `prompt` field is ignored and reported as prompt_ignored)
          * per-window routing: English windows stay on v0.6; Kannada / Hindi / Telugu windows (by the script of the
            v0.6 output, or the request `language`), and any window that loops or hits the token cap, go to Saaras v4
            via Even's gateway. If Saaras fails or its cap is hit, the v0.6 text is kept and flagged.
          * number / decimal post-processor (numfmt.normalize) on every window's final text
          `route=0` turns the Saaras routing off and `vad=0` the VAD gate (speech_s is still reported), for measurement.
"""
import ast, io, os, subprocess, time, threading, zlib, json, logging, re, unicodedata, sys
import numpy as np, torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import PlainTextResponse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numfmt
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(ROOT, "model"))
MODEL_ID = "even-opd-stt-v0.6"
DEFAULT_CONFIG = os.environ.get("STT_CONFIG", "w1")
CR = float(os.environ.get("CR", "2.4"))
PT = 120
CFG = {
    "legacy": dict(win=(float(os.environ.get("WIN_MIN", "15")), float(os.environ.get("WIN_MAX", "20"))), maxnew=int(os.environ.get("MAX_NEW", "220")),
                   vad=False, prompt=True, route=False, numfmt=False),
    "w1": dict(win=(float(os.environ.get("W1_MIN", "24")), float(os.environ.get("W1_MAX", "28"))), maxnew=int(os.environ.get("W1_MAX_NEW", "440")),
               vad=True, prompt=False, route=os.environ.get("W1_ROUTE", "1") == "1", numfmt=True),
}
VAD_MIN_SPEECH = float(os.environ.get("VAD_MIN_SPEECH", "0.3"))
VAD_THR = float(os.environ.get("VAD_THR", "0.5"))
LATIN_EN = float(os.environ.get("LATIN_EN", "0.8"))
BATCH = int(os.environ.get("BATCH", "4"))
TOKEN_FILE = os.environ.get("TOKEN_FILE", "")
SR = 16000
log = logging.getLogger("opd-stt"); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_src = open(os.path.join(MODEL_DIR, "decode_v06.py")).read()
_ns = {"zlib": zlib}
for node in ast.parse(_src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("collapse", "cratio"):
        exec(compile(ast.Module([node], []), "decode_v06.py", "exec"), _ns)
collapse, cratio = _ns["collapse"], _ns["cratio"]

from transformers import WhisperForConditionalGeneration, WhisperProcessor
DEV = "mps" if torch.backends.mps.is_available() and os.environ.get("FORCE_CPU") != "1" else "cpu"
DT = torch.float16 if DEV == "mps" else torch.float32
P = WhisperProcessor.from_pretrained(MODEL_DIR)
P.tokenizer.set_prefix_tokens(language=None, task="transcribe", predict_timestamps=False)
SOP = P.tokenizer.convert_tokens_to_ids("<|startofprev|>")
M = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR, torch_dtype=DT).to(DEV).eval()
M.generation_config.forced_decoder_ids = None
LOCK = threading.Lock()
STATS = {"requests": 0, "audio_s": 0.0, "proc_s": 0.0, "cr_retries": 0, "cr_kept": 0, "by_config": {}, "windows": {}}
try:
    from silero_vad import load_silero_vad, get_speech_timestamps
    VAD = load_silero_vad()
except Exception as e:
    VAD = None; log.warning("silero VAD unavailable: %r", e)
try:
    import sarvam_client
except Exception as e:
    sarvam_client = None; log.warning("sarvam client unavailable: %r", e)
log.info("loaded %s on %s dtype %s default_config=%s vad=%s sarvam=%s", MODEL_DIR, DEV, DT, DEFAULT_CONFIG, VAD is not None, sarvam_client is not None)

def prefix(language):
    if language:
        P.tokenizer.set_prefix_tokens(language=language, task="transcribe", predict_timestamps=False)
        pre = P.tokenizer.prefix_tokens
        P.tokenizer.set_prefix_tokens(language=None, task="transcribe", predict_timestamps=False)
        return pre
    return P.tokenizer.prefix_tokens

def prompt_ids(prompt):
    if not prompt or not prompt.strip(): return []
    hs, seen = [], set()
    for h in [x.strip() for x in prompt.replace("\n", ",").split(",")]:
        if h and h.lower() not in seen: seen.add(h.lower()); hs.append(h)
    tk = lambda t: P.tokenizer.encode(" " + t, add_special_tokens=False)
    while hs and len(tk(", ".join(hs))) > PT: hs.pop()
    return [SOP] + tk(", ".join(hs))[:PT] if hs else []

def load_audio(b):
    p = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                        "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"], input=b, capture_output=True)
    if p.returncode != 0: raise HTTPException(400, "ffmpeg could not decode audio: " + p.stderr.decode()[:300])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()

def windows(x, wmin, wmax):
    out, i, n = [], 0, len(x)
    while i < n:
        if n - i <= wmax * SR: out.append((i, n)); break
        a, b = i + int(wmin * SR), i + int(wmax * SR)
        f = 1600; seg = x[a:b][: (b - a) // f * f].reshape(-1, f)
        cut = a + int(np.argmin((seg ** 2).mean(1))) * f + f // 2
        out.append((i, cut)); i = cut
    return out

def speech_seconds(x):
    if VAD is None: return None
    ts = get_speech_timestamps(torch.from_numpy(x), VAD, sampling_rate=SR, threshold=VAD_THR)
    return sum(t["end"] - t["start"] for t in ts) / SR

def has_repeat(t, k=4):   # same as the torture scorer's loop test
    w = t.split()
    for n in range(1, 9):
        for i in range(0, max(0, len(w) - n * k + 1)):
            g = w[i:i + n]
            if all(w[i + j * n:i + (j + 1) * n] == g for j in range(1, k)): return True
    return False

def loopy(raw): return bool(raw) and ((len(raw) >= 100 and cratio(raw) > CR) or has_repeat(raw))

def script_lang(t):
    c = {"en": 0, "kn": 0, "hi": 0, "te": 0}
    for ch in t or "":
        if not unicodedata.category(ch).startswith("L"): continue
        o = ord(ch)
        if 0x0C80 <= o <= 0x0CFF: c["kn"] += 1
        elif 0x0C00 <= o <= 0x0C7F: c["te"] += 1
        elif 0x0900 <= o <= 0x097F: c["hi"] += 1
        elif ch.isascii(): c["en"] += 1
    tot = sum(c.values())
    if not tot: return None
    if c["en"] / tot >= LATIN_EN: return "en"
    return max(("kn", "hi", "te"), key=lambda k: c[k])

def generate(f, di, maxnew, sample=False):
    kw = dict(do_sample=True, temperature=0.2) if sample else dict(do_sample=False)
    with torch.no_grad():
        g = M.generate(input_features=f, decoder_input_ids=di, max_new_tokens=maxnew, num_beams=1, **kw)
    if di.shape[1] and g.shape[1] > di.shape[1] and torch.equal(g[0, :di.shape[1]].cpu(), di[0].cpu()):
        g = g[:, di.shape[1]:]
    return g

def decode(cs, pp, pre, maxnew):
    """returns final texts, token counts, raw (pre-guard) texts"""
    out, ntok, raws = [], [], []
    for i in range(0, len(cs), BATCH):
        f = P.feature_extractor(cs[i:i + BATCH], sampling_rate=SR, return_tensors="pt").input_features.to(DEV, DT)
        di = torch.tensor([pp + pre] * f.shape[0], device=DEV)
        g = generate(f, di, maxnew)
        txt = [t.strip() for t in P.tokenizer.batch_decode(g, skip_special_tokens=True)]
        ntok += [int((row != P.tokenizer.pad_token_id).sum()) for row in g]
        for j, t in enumerate(txt):
            if len(t) >= 100 and cratio(t) > CR:
                STATS["cr_retries"] += 1
                t2 = P.tokenizer.batch_decode(generate(f[j:j+1], di[j:j+1], maxnew, True), skip_special_tokens=True)[0].strip()
                if cratio(t2) < cratio(t): txt[j] = t2; STATS["cr_kept"] += 1
        raws += txt
        out += [collapse(t) for t in txt]
    return out, ntok, raws

app = FastAPI(title="Even OPD STT v0.6 (research preview, benchmark / shadow only)")

def check_auth(req):
    if not TOKEN_FILE: return
    tok = open(TOKEN_FILE).read().strip()
    if req.headers.get("authorization", "") != "Bearer " + tok: raise HTTPException(401, "bad or missing bearer token")

@app.get("/healthz")
def healthz():
    return {"ok": True, "model": MODEL_ID, "device": DEV, "dtype": str(DT).replace("torch.", ""), "default_config": DEFAULT_CONFIG,
            "configs": {k: {**v, "win": list(v["win"])} for k, v in CFG.items()}, "vad": VAD is not None,
            "sarvam": None if sarvam_client is None else {"model": sarvam_client.MODEL, "cap_inr": str(sarvam_client.CAP_INR), "spent_inr": str(sarvam_client.spent())},
            "stats": STATS, "note": "research preview; not cleared for patient care; benchmark / shadow only"}

@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "even-healthcare",
            "root": "whisper-large-v3 fine-tune round C1 (7 Dec 2026)", "configs": list(CFG)}]}

def run_w1(x, w, cfg, language, route, vad=True):
    n = len(w); segs = [None] * n
    speech = [speech_seconds(x[a:b]) for a, b in w] if cfg["vad"] else [None] * n
    gate = cfg["vad"] and vad
    keep = [k for k in range(n) if not gate or speech[k] is None or speech[k] >= VAD_MIN_SPEECH]
    txt, ntok, raws = decode([x[w[k][0]:w[k][1]] for k in keep], [], prefix(None), cfg["maxnew"]) if keep else ([], [], [])
    for k in range(n): segs[k] = {"engine": "vad_skip", "text": "", "speech_s": speech[k], "tokens_generated": 0}
    for k, t, nt, raw in zip(keep, txt, ntok, raws):
        lang = language or script_lang(t); cap = nt >= cfg["maxnew"]; lp = loopy(raw)
        s = {"engine": "v0.6", "text": t, "raw": raw, "speech_s": speech[k], "tokens_generated": nt, "hit_token_cap": cap, "loop": lp, "lang": lang}
        why = [r for r, c in (("lang_" + str(lang), lang not in ("en", None)), ("cap", cap), ("loop", lp)) if c]
        if why: s["route_reason"] = why
        if route and why:
            a, b = w[k]
            if sarvam_client is None: s["route_error"] = "no_sarvam_client"
            else:
                r = sarvam_client.transcribe(x[a:b], SR, caller="w1")
                if r.get("text") is not None:
                    s.update(engine=sarvam_client.MODEL, v06_text=t, text=r["text"], saaras_lang=r.get("lang"))
                else: s["route_error"] = r.get("err")
        segs[k] = s
    for s in segs:
        if cfg["numfmt"] and s["text"]: s["text"] = numfmt.normalize(s["text"])
        STATS["windows"][s["engine"]] = STATS["windows"].get(s["engine"], 0) + 1
    return segs

@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request, file: UploadFile = File(...), model: str = Form(MODEL_ID),
                         prompt: str = Form(""), language: str = Form(""), response_format: str = Form("json"),
                         temperature: float = Form(0.0), config: str = Form(""), route: str = Form(""), vad: str = Form("")):
    check_auth(request)
    if response_format not in ("json", "verbose_json", "text"):
        raise HTTPException(400, "response_format must be json, verbose_json or text")
    cname = (config or DEFAULT_CONFIG).strip().lower()
    if cname not in CFG: raise HTTPException(400, "config must be one of " + ", ".join(CFG))
    cfg = CFG[cname]; lang = language.strip().lower() or None
    do_route = cfg["route"] and route.strip() not in ("0", "false", "off")
    t0 = time.time(); x = load_audio(await file.read()); dur = len(x) / SR
    if dur < 0.1: raise HTTPException(400, "audio is empty")
    w = windows(x, *cfg["win"])
    with LOCK:
        t1 = time.time()
        if cname == "legacy":
            pp = prompt_ids(prompt) if cfg["prompt"] else []
            txt, ntok, _ = decode([x[a:b] for a, b in w], pp, prefix(lang), cfg["maxnew"])
            segs = [{"engine": "v0.6", "text": t, "tokens_generated": n, "hit_token_cap": n >= cfg["maxnew"]} for t, n in zip(txt, ntok)]
        else:
            pp = []; segs = run_w1(x, w, cfg, lang, do_route, vad.strip() not in ("0", "false", "off"))
        dt = time.time() - t1
    for k, ((a, b), s) in enumerate(zip(w, segs)): s.update(id=k, start=round(a / SR, 2), end=round(b / SR, 2))
    text = " ".join(s["text"] for s in segs if s["text"]).strip()
    total = time.time() - t0
    STATS["requests"] += 1; STATS["audio_s"] += dur; STATS["proc_s"] += total; STATS["by_config"][cname] = STATS["by_config"].get(cname, 0) + 1
    log.info("req config=%s dur=%.1fs windows=%d decode=%.2fs total=%.2fs rtf=%.3f engines=%s", cname, dur, len(w), dt, total, total / dur,
             json.dumps({e: sum(1 for s in segs if s["engine"] == e) for e in {s["engine"] for s in segs}}))
    if response_format == "text": return PlainTextResponse(text)
    if response_format == "json": return {"text": text}
    return {"task": "transcribe", "config": cname, "language": language or "auto", "duration": round(dur, 2), "text": text,
            "segments": segs, "model": MODEL_ID, "device": DEV, "route": do_route,
            "timing": {"decode_s": round(dt, 3), "total_s": round(total, 3), "rtf": round(total / dur, 4)},
            "prompt_tokens": len(pp), "prompt_ignored": bool(prompt.strip()) and not cfg["prompt"]}
