"""Saaras v4 via Even's clinical-infra API gateway (SigV4 execute-api), for the Round D week-1 router.
GCP SA key (path only, never logged) -> Google ID token via IAM Credentials -> AWS STS web identity -> SigV4.
Ledger: one line per call, no transcript text. A hard INR cap is checked before every call."""
import io, json, os, threading, time, datetime
from decimal import Decimal
import requests, boto3, soundfile as sf
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from google.oauth2 import service_account
from google.auth import impersonated_credentials
from google.auth.transport.requests import Request
from urllib3.filepost import encode_multipart_formdata

SA_KEY = os.environ.get("SARVAM_SA_KEY", os.path.expanduser("~/dev/round-d/secrets/sa-key.json"))
AUDIENCE, ROLE_ARN, REGION = "588427270277", "arn:aws:iam::782595373278:role/GCPBedrockRole", "ap-south-1"
BASE = "https://mdpaqsb1m8.execute-api.ap-south-1.amazonaws.com/clinical-infra"
MODEL = os.environ.get("SARVAM_MODEL", "saaras:v4")
RATE_INR_PER_HOUR = Decimal("30")
CAP_INR = Decimal(os.environ.get("SARVAM_CAP_INR", "500"))
LEDGER = os.environ.get("SARVAM_LEDGER", os.path.expanduser("~/dev/round-d/logs/sarvam-ledger.jsonl"))
_lk = threading.Lock(); _creds = None; _exp = 0.0

def _sts():
    global _creds, _exp
    with _lk:
        if _creds is not None and time.time() < _exp - 600: return _creds
        src = service_account.Credentials.from_service_account_file(SA_KEY, scopes=["https://www.googleapis.com/auth/cloud-platform"])
        c = impersonated_credentials.IDTokenCredentials(impersonated_credentials.Credentials(source_credentials=src,
                target_principal=src.service_account_email, target_scopes=["https://www.googleapis.com/auth/cloud-platform"]),
                target_audience=AUDIENCE, include_email=True)
        c.refresh(Request())
        cr = boto3.client("sts", region_name=REGION).assume_role_with_web_identity(RoleArn=ROLE_ARN, RoleSessionName="round-d-w1", WebIdentityToken=c.token)["Credentials"]
        _creds = Credentials(cr["AccessKeyId"], cr["SecretAccessKey"], cr["SessionToken"]); _exp = cr["Expiration"].timestamp()
        return _creds

_SP = {"t": None, "off": 0}
def spent():
    """INR spent so far (status ok). Incremental: only ledger lines appended since the last call are parsed (the full re-read per
    call made a 24-thread relabel CPU-bound once the ledger passed ~30k lines). Still counts other processes' appends."""
    if not os.path.exists(LEDGER): return Decimal("0")
    with _lk:
        if _SP["t"] is None: _SP["t"] = Decimal("0")
        with open(LEDGER, "rb") as f:
            f.seek(_SP["off"]); chunk = f.read()
        end = chunk.rfind(b"\n") + 1; _SP["off"] += end
        for l in chunk[:end].splitlines():
            try: r = json.loads(l)
            except Exception: continue
            if r.get("status") == "ok": _SP["t"] += Decimal(str(r.get("inr", 0)))
        return _SP["t"]

def inr(sec): return (Decimal(str(round(sec, 3))) * RATE_INR_PER_HOUR / Decimal(3600)).quantize(Decimal("0.0001"))

def transcribe(x, sr=16000, mode="codemix", caller="w1", tag=""):
    """x: float32 mono, <= 28 s. Returns dict(text, lang, http, latency_s) or dict(text=None, err=...)."""
    d = min(len(x) / sr, 28.0)
    if spent() + inr(d) > CAP_INR: return {"text": None, "err": "sarvam_cap"}
    b = io.BytesIO(); sf.write(b, x[: int(28 * sr)], sr, format="WAV", subtype="PCM_16")
    body, ct = encode_multipart_formdata({"file": ("audio.wav", b.getvalue(), "audio/wav"), "model": MODEL, "mode": mode})
    url = BASE + "/speech-to-text"; r = None; t0 = time.time()
    for k in range(3):
        req = AWSRequest(method="POST", url=url, data=body, headers={"Content-Type": ct, "Accept": "application/json"})
        SigV4Auth(_sts(), "execute-api", REGION).add_auth(req)
        try:
            r = requests.post(url, data=body, headers=dict(req.headers), timeout=90)
            if r.status_code == 200: break
        except requests.RequestException: r = None
        time.sleep(2 + 3 * k)
    lat = round(time.time() - t0, 3); ok = r is not None and r.status_code == 200
    js = r.json() if ok else {}
    text = (js.get("transcript") or "").strip() if ok else None
    with _lk:
        os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
        with open(LEDGER, "a") as f:
            f.write(json.dumps({"ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "caller": caller, "tag": tag,
                                "model": MODEL, "audio_s": round(d, 3), "inr": str(inr(d)), "status": "ok" if ok else "error",
                                "http": r.status_code if r is not None else None, "latency_s": lat, "chars": len(text or "")}) + "\n")
    return {"text": text, "lang": js.get("language_code"), "http": r.status_code if r is not None else None, "latency_s": lat} if ok else {"text": None, "err": "http_%s" % (r.status_code if r is not None else "none")}
