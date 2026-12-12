"""Round E label-panel API members (box side). No human transcription anywhere.
Members: gemini-transcribe-1 / gemini-3.5-transcribe (VERBATIM transcription mode), gemini-3.8-flash / gemini-3.1-pro-preview
(prompted verbatim transcription), Saaras v4 / v3 (clinical-infra gateway). Patient audio only goes to Vertex Gemini and the
Sarvam gateway (both cleared). Keys by path only (VERTEX_KEY, SARVAM_SA_KEY env).
usage: members.py MEMBER --items I --out O [--cap-usd X]
  MEMBER in: gt1 | g35t | g38f | g31p | saaras4 | saaras3
Ledger: $PANEL_LEDGER (no text)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "round-d", "serve"))
from panel_rd import rows, run_pool, ledger, spent, quiet_cuts

GEM = {"gt1": ("gemini-transcribe-1", "transcribe", "us"), "g35t": ("gemini-3.5-transcribe", "transcribe", "us"),
       "g38f": ("gemini-3.8-flash", "prompt", "global"), "g31p": ("gemini-3.1-pro-preview", "prompt", "global")}
# USD: transcribe models per audio minute; prompted models per token (in, out) - conservative list prices
PRICE = {"transcribe": 0.003, "gemini-3.8-flash": (1.0e-6, 3.0e-6), "gemini-3.1-pro-preview": (2.0e-6, 12.0e-6)}
PROMPT = """Transcribe this Indian outpatient clinic audio VERBATIM. Write exactly what is spoken, every word, including repetitions and fillers; do not summarise, translate, correct or add anything.
Script: Hindi in Devanagari, Kannada in Kannada script, Telugu in Telugu script, English words (including drug names, medical terms) in Latin script; keep code-mixing as spoken.
Numbers as ASCII digits. If nothing intelligible is spoken, return an empty string. Output only the transcript text, no labels or commentary."""

def gemini(member, items, out, cap):
    from google.oauth2 import service_account
    from google import genai
    from google.genai import types
    import soundfile as sf
    model, kind, loc = GEM[member]; key = os.environ["VERTEX_KEY"]
    cr = service_account.Credentials.from_service_account_file(key, scopes=["https://www.googleapis.com/auth/cloud-platform"])
    cl = genai.Client(enterprise=True, project=json.load(open(key))["project_id"], location=loc, credentials=cr)
    def one(it):
        if spent(member) > cap: print(member, "cap reached", flush=True); return None
        dur = sf.info(it["wav"]).duration; part = types.Part.from_bytes(data=open(it["wav"], "rb").read(), mime_type="audio/flac" if it["wav"].endswith(".flac") else "audio/wav"); err = ""
        for k in range(4):
            try:
                if kind == "transcribe":
                    r = cl.models.generate_content(model=model, contents=[part],
                        config=types.GenerateContentConfig(audio_transcription_config=types.AudioTranscriptionConfig(mode="VERBATIM")))
                    ps = getattr(r, "parts", None) or []
                    text = " ".join(p.text.strip() for p in ps if getattr(p, "text", None)).strip(); usd = dur / 60 * PRICE["transcribe"]
                else:
                    r = cl.models.generate_content(model=model, contents=[part, PROMPT],
                        config=types.GenerateContentConfig(temperature=0, max_output_tokens=8192))
                    text = (r.text or "").strip(); u = r.usage_metadata; pi, po = PRICE[model]
                    usd = (u.prompt_token_count or 0) * pi + ((u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)) * po
                ledger(member=member, id=it["id"], audio_s=round(dur, 2), usd=round(usd, 6), status="ok")
                return {"id": it["id"], "text": text}
            except Exception as e:
                err = type(e).__name__ + ": " + str(e)[:200]; time.sleep(3 + 6 * k)
        ledger(member=member, id=it["id"], usd=0, status="error", err=err[:200]); return {"id": it["id"], "text": None, "err": err}
    run_pool(items, one, out, 6)

def saaras(member, items, out):
    os.environ["SARVAM_MODEL"] = "saaras:v4" if member == "saaras4" else "saaras:v3"
    import soundfile as sf, sarvam_client as sc
    assert sc.MODEL == os.environ["SARVAM_MODEL"]
    def one(it):
        x, sr = sf.read(it["wav"], dtype="float32")
        if x.ndim > 1: x = x.mean(1)
        parts, errs = [], []
        for a, b in quiet_cuts(x, sr):
            if b - a < int(0.3 * sr): continue
            r = sc.transcribe(x[a:b], sr, caller="round-e-" + member, tag=it["id"])
            if r.get("text") is None: errs.append(r.get("err"))
            elif r["text"]: parts.append(r["text"])
        return {"id": it["id"], "text": " ".join(parts) if not errs else None, "err": errs or None}
    run_pool(items, one, out, 6)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("member"); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cap-usd", type=float, default=10.0); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); its = rows(a.items)[: a.limit or None]
    if a.member in GEM: gemini(a.member, its, a.out, a.cap_usd)
    else: saaras(a.member, its, a.out)
