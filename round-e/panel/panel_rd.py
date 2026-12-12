"""Round D AI grading panel. No human transcription anywhere: references are the panel's adjudicated output.
Members transcribe independently:  gemini (gemini-transcribe-1, VERBATIM, no vocabulary, no drug list),
saaras (Saaras v4 via the clinical-infra gateway), indic (IndicConformer-600M, run on Modal by indic_modal.py; no English).
Claude Opus on Bedrock adjudicates with the Rx as spelling context only.

Items jsonl: {"id", "wav" (local 16 kHz mono), "lang" (en|hi|kn|te), "rx": {"drugs":[], "doses":[], "dx":[], "tests":[]}, "text" (synthetic sets only)}
usage:
  panel.py gemini     --items I --out O            (VERTEX_KEY env = SA key path; never printed)
  panel.py saaras     --items I --out O            (SARVAM_SA_KEY env)
  panel.py adjudicate --items I --members gemini=G,saaras=S,indic=N --out O [--no-rx]   (BEDROCK_SA_KEY env)
  panel.py score      --items I --members gemini=G,saaras=S,indic=N,panel=P [--ref text|panel] --out R.json
Spend ledgers (no transcript text) go to $PANEL_LEDGER (default ./panel-ledger.jsonl)."""
import argparse, concurrent.futures as cf, datetime, io, json, os, re, sys, threading, time, unicodedata
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serve"))
LEDGER = os.environ.get("PANEL_LEDGER", "panel-ledger.jsonl"); _lk = threading.Lock()
GEMINI_USD_PER_MIN = 0.003; OPUS_IN, OPUS_OUT = 5e-6, 25e-6
OPUS = os.environ.get("OPUS_MODEL", "global.anthropic.claude-opus-4-6-v1")

def ledger(**kw):
    kw["ts"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    with _lk, open(LEDGER, "a") as f: f.write(json.dumps(kw) + "\n")

def spent(member):
    if not os.path.exists(LEDGER): return 0.0
    return sum(json.loads(l).get("usd", 0) for l in open(LEDGER) if json.loads(l).get("member") == member)

def rows(p): return [json.loads(l) for l in open(p) if l.strip()]
def done_ids(p): return {r["id"] for r in rows(p)} if os.path.exists(p) else set()

def run_pool(items, fn, out, workers):
    todo = [it for it in items if it["id"] not in done_ids(out)]
    with cf.ThreadPoolExecutor(workers) as ex, open(out, "a") as fo:
        for r in ex.map(fn, todo):
            if r is None: continue
            with _lk: fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
    print(out, len(done_ids(out)), "/", len(items), flush=True)

# ---------------- members ----------------
def gemini(items, out, cap_usd):
    from google.oauth2 import service_account
    from google import genai
    from google.genai import types
    key = os.environ["VERTEX_KEY"]
    cr = service_account.Credentials.from_service_account_file(key, scopes=["https://www.googleapis.com/auth/cloud-platform"])
    cl = genai.Client(enterprise=True, project=json.load(open(key))["project_id"], location="us", credentials=cr)
    import soundfile as sf
    def one(it):
        dur = sf.info(it["wav"]).duration
        if spent("gemini") + dur / 60 * GEMINI_USD_PER_MIN > cap_usd: print("gemini cap reached", flush=True); return None
        for k in range(4):
            try:
                r = cl.models.generate_content(model="gemini-transcribe-1",
                    contents=[types.Part.from_bytes(data=open(it["wav"], "rb").read(), mime_type="audio/wav")],
                    config=types.GenerateContentConfig(audio_transcription_config=types.AudioTranscriptionConfig(mode="VERBATIM")))
                parts = getattr(r, "parts", None) or []
                text = " ".join(p.text.strip() for p in parts if getattr(p, "text", None)).strip()
                langs = [getattr(getattr(p, "audio_transcription", None), "language_code", None) for p in parts]
                ledger(member="gemini", id=it["id"], audio_s=round(dur, 2), usd=round(dur / 60 * GEMINI_USD_PER_MIN, 5), status="ok")
                return {"id": it["id"], "text": text, "langs": [l for l in langs if l]}
            except Exception as e:
                err = type(e).__name__ + ": " + str(e)[:200]; time.sleep(3 + 5 * k)
        ledger(member="gemini", id=it["id"], usd=0, status="error", err=err[:200]); return {"id": it["id"], "text": None, "err": err}
    run_pool(items, one, out, 4)

def quiet_cuts(x, sr=16000, lo_s=20.0, hi_s=27.5):
    import numpy as np
    out, s, n, f = [], 0, len(x), int(0.1 * sr)
    while n - s > hi_s * sr:
        lo, hi = s + int(lo_s * sr), s + int(hi_s * sr)
        e = [float(np.sqrt(np.mean(x[i:i + f] ** 2))) for i in range(lo, hi - f, f)]
        c = lo + int(np.argmin(e)) * f + f // 2; out.append((s, c)); s = c
    out.append((s, n)); return out

def saaras(items, out):
    import soundfile as sf, sarvam_client as sc
    def one(it):
        x, sr = sf.read(it["wav"], dtype="float32")
        if x.ndim > 1: x = x.mean(1)
        parts, errs = [], []
        for a, b in quiet_cuts(x, sr):
            if b - a < int(0.3 * sr): continue
            r = sc.transcribe(x[a:b], sr, caller="panel", tag=it["id"])
            if r.get("text") is None: errs.append(r.get("err"))
            elif r["text"]: parts.append(r["text"])
        return {"id": it["id"], "text": " ".join(parts) if not errs else None, "err": errs or None}
    run_pool(items, one, out, 4)

# ---------------- adjudication ----------------
SYS = """You adjudicate speech-to-text outputs for Indian outpatient (OPD) clinic audio. Several ASR systems transcribed the SAME audio independently. You never hear the audio; you reconstruct the most likely verbatim transcript from their outputs.
Rules:
1. Use only words that at least one system produced (allowing for script differences and obvious phonetic spelling variants). Do not summarise, translate, tidy grammar or add content.
2. Where systems disagree, prefer the reading supported by more systems; break ties by phonetic plausibility and context.
3. The Rx (prescription) list is spelling context ONLY: if a system heard something phonetically close to an Rx drug, dose, diagnosis or test, write it with the Rx spelling. Never insert an Rx item that no system heard in some form.
4. Script: Hindi in Devanagari, Kannada in Kannada script, Telugu in Telugu script, English words (including drug names and medical terms) in Latin script. Code-mixing stays code-mixed.
5. Numbers: ASCII digits, a space before units, decimals kept (0.5 mg, 5 दिन, 1-0-1).
6. If the systems' outputs are empty or nonsense noise, return an empty transcript.
Reply with JSON only: {"transcript": "...", "rx_heard": ["Rx items you judged spoken"], "confidence": "high|medium|low"}"""

def bedrock_client():
    import boto3, sarvam_client as sc
    os.environ.setdefault("SARVAM_SA_KEY", os.environ.get("BEDROCK_SA_KEY", ""))
    c = sc._sts()
    return boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id=c.access_key,
                        aws_secret_access_key=c.secret_key, aws_session_token=c.token)

SONNET = "global.anthropic.claude-sonnet-4-6"; SONNET_IN, SONNET_OUT = 3e-6, 15e-6
def adjudicate(items, members, out, use_rx, cap_usd, model=None):
    MID = model or OPUS; LED = "sonnet" if MID == SONNET else "opus"; PIN, POUT = (SONNET_IN, SONNET_OUT) if MID == SONNET else (OPUS_IN, OPUS_OUT)
    M = {k: {r["id"]: r for r in rows(v)} for k, v in members.items()}
    st = {"c": bedrock_client(), "t": time.time()}
    def one(it):
        if spent(LED) > cap_usd: print(LED, "cap reached", flush=True); return None
        hyps = {k: (M[k].get(it["id"]) or {}).get("text") for k in M}
        hyps = {k: v for k, v in hyps.items() if v is not None}
        if not hyps: return None
        rx = it.get("rx") or {}
        rx_txt = "; ".join(f"{k}: {', '.join(v)}" for k, v in rx.items() if v) if use_rx else ""
        names = {k: f"System {chr(65 + i)}" for i, k in enumerate(sorted(hyps))}   # blind the adjudicator to engine identity
        msg = f"Expected main language: {it.get('lang', 'unknown')}\nRx: {rx_txt or '(none provided)'}\n\n" + \
              "\n\n".join(f"{names[k]}:\n{hyps[k] or '(empty)'}" for k in sorted(hyps))
        for k in range(4):
            try:
                if time.time() - st["t"] > 2400: st["c"] = bedrock_client(); st["t"] = time.time()
                r = st["c"].converse(modelId=MID, system=[{"text": SYS}], messages=[{"role": "user", "content": [{"text": msg}]}],
                                     inferenceConfig={"maxTokens": 12000, "temperature": 0})
                u = r["usage"]; usd = u["inputTokens"] * PIN + u["outputTokens"] * POUT
                ledger(member=LED, id=it["id"], usd=round(usd, 5), tin=u["inputTokens"], tout=u["outputTokens"], status="ok")
                t = r["output"]["message"]["content"][0]["text"]; j = json.loads(t[t.index("{"): t.rindex("}") + 1])
                return {"id": it["id"], "text": j.get("transcript", ""), "rx_heard": j.get("rx_heard", []), "confidence": j.get("confidence"),
                        "members": sorted(hyps), "rx_used": bool(rx_txt)}
            except Exception as e:
                err = type(e).__name__ + ": " + str(e)[:200]; time.sleep(3 + 5 * k)
        return {"id": it["id"], "text": None, "err": err}
    run_pool(items, one, out, 6)

# ---------------- scoring ----------------
_ur = None
def roman(s):
    global _ur
    if _ur is None:
        import uroman; _ur = uroman.Uroman()
    return _ur.romanize_string(s)

UNIT_RX = [(r"\bmi+l+i*gra+m+s?\b", "mg"), (r"\bmi+l+i*li+t(?:a|e)?r+s?\b", "ml"), (r"\bmi+k+ro+gra+m+s?\b", "mcg"), (r"\bta+b+le+t+\b", "tablet")]
def phon(s):
    """Script-neutral comparison form: native-script transliterations of English words (e.g. Kannada 'ಮಿಲಿಗ್ರಾಂ',
    Telugu 'టాబ్లెట్') and Latin spellings meet here. Applied identically to reference and hypothesis."""
    s = s.replace("ph", "f").replace("w", "v").replace("z", "j")
    s = re.sub(r"([aeiou])[aeiou]+", r"\1", s); s = re.sub(r"([a-z])\1+", r"\1", s)
    for a, b in UNIT_RX: s = re.sub(a, b, s)
    return s

SCRIPT = {"hi": (0x0900, 0x097F), "kn": (0x0C80, 0x0CFF), "te": (0x0C00, 0x0C7F)}
def script_share(text, lang):
    """Share of Indic letters written in the expected script for lang (Telugu in Kannada script scores low)."""
    if lang not in SCRIPT: return None
    ind = [c for c in text or "" if 0x0900 <= ord(c) <= 0x0DFF and c.isalpha()]
    if not ind: return None
    lo, hi = SCRIPT[lang]; return sum(lo <= ord(c) <= hi for c in ind) / len(ind)

def norm(s, rom=False):
    import numfmt
    s = numfmt.normalize(s or "")
    s = unicodedata.normalize("NFC", s).lower()
    if rom: s = phon(roman(s).lower())
    s = re.sub(r"[^\w\s.]|(?<!\d)\.|\.(?!\d)", " ", s)
    return re.sub(r"\s+", " ", s).strip()

try:
    from rapidfuzz.distance import Levenshtein as _Lv
except ImportError:
    _Lv = None

def ed(a, b):
    if _Lv is not None: return _Lv.distance(a, b)
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def rates(ref, hyp, rom):
    r, h = norm(ref, rom), norm(hyp, rom)
    rc, hc = r.replace(" ", ""), h.replace(" ", "")
    return ed(rc, hc), max(len(rc), 1), ed(r.split(), h.split()), max(len(r.split()), 1)

def term_hit(term, hyp):
    """Rx-anchored check: is the term present (romanised, tolerant to 1 edit per 5 chars)?"""
    t, h = norm(term, True).replace(" ", ""), norm(hyp, True).replace(" ", "")
    if not t: return None
    if t in h: return True
    k, tol = len(t), max(1, len(t) // 5)
    return any(ed(t, h[i:i + k]) <= tol for i in range(0, max(1, len(h) - k + 1)))

def score(items, members, ref, out):
    M = {k: {r["id"]: r for r in rows(v)} for k, v in members.items()}
    res = {"ref": ref, "n_items": len(items), "members": {}, "agreement": {}}
    by_lang = {}
    for it in items: by_lang.setdefault(it.get("lang", "?"), []).append(it)
    for m in M:
        agg = {}
        for L, its in list(by_lang.items()) + [("all", items)]:
            ce = cn = we = wn = n = 0; th = tn = 0; ss = []
            for it in its:
                h = (M[m].get(it["id"]) or {}).get("text")
                r = it.get("text") if ref == "text" else (M.get("panel", {}).get(it["id"]) or {}).get("text")
                if h is None or r is None or (m == "panel" and ref == "panel"): continue
                a, b, c, d = rates(r, h, True); ce += a; cn += b; we += c; wn += d; n += 1
                v = script_share(h, it.get("lang")); ss += [v] if v is not None else []
                for t in (it.get("rx") or {}).get("drugs", []):
                    if term_hit(t, r):
                        tn += 1; th += bool(term_hit(t, h))
            if n: agg[L] = {"n": n, "cer_rom": round(ce / cn, 4), "wer_rom": round(we / wn, 4),
                            "rx_drug_recall": round(th / tn, 4) if tn else None, "rx_drug_n": tn,
                            "script_ok": round(sum(ss) / len(ss), 4) if ss else None}
        res["members"][m] = agg
    ks = [k for k in M if k != "panel"]
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            ce = cn = n = agree = 0
            for it in items:
                ha, hb = (M[a].get(it["id"]) or {}).get("text"), (M[b].get(it["id"]) or {}).get("text")
                if ha is None or hb is None: continue
                x, y, _, _ = rates(ha, hb, True); ce += x; cn += y; n += 1; agree += (x / y) <= 0.15
            if n: res["agreement"][f"{a}~{b}"] = {"n": n, "cer_rom": round(ce / cn, 4), "items_cer_le_0.15": round(agree / n, 4)}
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False); print(json.dumps(res, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--members", default=""); ap.add_argument("--no-rx", action="store_true"); ap.add_argument("--ref", default="text")
    ap.add_argument("--cap-usd", type=float, default=15.0); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); its = rows(a.items)[: a.limit or None]
    mem = dict(kv.split("=", 1) for kv in a.members.split(",") if kv)
    if a.cmd == "gemini": gemini(its, a.out, a.cap_usd)
    elif a.cmd == "saaras": saaras(its, a.out)
    elif a.cmd == "adjudicate": adjudicate(its, mem, a.out, not a.no_rx, a.cap_usd)
    elif a.cmd == "score": score(its, mem, a.ref, a.out)
