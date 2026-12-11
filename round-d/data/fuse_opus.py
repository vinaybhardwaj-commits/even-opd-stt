"""Opus fusion of D-b three-way splits (v4 / v3 / v0.6 all pairwise romanised CER > 0.15). Batches B rows per Bedrock call
(shared system prompt), systems anonymised and order-shuffled per row, consult prescription hints as spelling context only.
Spend goes to PANEL_LEDGER (member "opus-db"); stops when that member's spend passes --cap-usd. Resumable.
usage: python fuse_opus.py --inp split3.jsonl --hints hints_train.jsonl --out fused.jsonl --cap-usd 150 [--batch 10] [--limit N]"""
import argparse, json, os, sys, random, time, threading
import concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "panel")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serve"))
import panel
SYS = """You fuse speech-to-text outputs for short segments (<= 20 s) of Indian outpatient (OPD) clinic audio. For each segment three ASR systems transcribed the SAME audio independently and disagree. You never hear the audio; reconstruct the most likely verbatim transcript.
Rules:
1. Use only words that at least one system produced (allowing script differences and phonetic spelling variants). Do not summarise, translate, tidy grammar or add content.
2. Prefer readings supported by two systems; otherwise choose by phonetic plausibility and clinical context. Drop text that looks like a repetition loop or hallucination that the other systems do not support.
3. The hint list is drug/test spelling context ONLY: if a system heard something phonetically close to a hint, use the hint spelling. Never insert a hint that no system heard.
4. Script: Hindi in Devanagari, Kannada in Kannada script, Telugu in Telugu script, English words (drug names, medical terms) in Latin script. Code-mixing stays code-mixed.
5. Numbers: ASCII digits, decimals kept (0.5 mg), dosing like 1-0-1.
6. If the segment is noise/silence or the systems share nothing, return "" with confidence "low".
Reply with JSON only: {"segments": [{"n": <segment number>, "transcript": "...", "confidence": "high|medium|low"}, ...]}"""
ap = argparse.ArgumentParser(); ap.add_argument("--inp"); ap.add_argument("--hints"); ap.add_argument("--out"); ap.add_argument("--cap-usd", type=float, default=150)
ap.add_argument("--batch", type=int, default=10); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
H = {}
for l in open(a.hints):
    r = json.loads(l); H[r["consult_uid"]] = list(dict.fromkeys(r.get("hints", [])))[:25]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l)
        if r.get("text") is not None: done.add(r["id"])
R = [r for r in panel.rows(a.inp) if r["id"] not in done][: a.limit or None]
B = [R[i:i + a.batch] for i in range(0, len(R), a.batch)]
lk = threading.Lock(); st = {"c": panel.bedrock_client(), "t": time.time()}; fo = open(a.out, "a")
def one(batch):
    if panel.spent("opus-db") > a.cap_usd: return "cap"
    parts = []
    for n, r in enumerate(batch, 1):
        sy = [r["v4"], r["v3"], r["v06"]]; random.Random(r["id"]).shuffle(sy)
        parts.append(f"### Segment {n}\nExpected main language: {r['lang']}\nHints: {', '.join(H.get(r.get('uid'), [])) or '(none)'}\n" +
                     "\n".join(f"System {c}: {t or '(empty)'}" for c, t in zip("ABC", sy)))
    msg = "\n\n".join(parts); err = None
    for k in range(4):
        try:
            with lk:
                if time.time() - st["t"] > 2400: st["c"] = panel.bedrock_client(); st["t"] = time.time()
                c = st["c"]
            resp = c.converse(modelId=panel.OPUS, system=[{"text": SYS}], messages=[{"role": "user", "content": [{"text": msg}]}], inferenceConfig={"maxTokens": 6000, "temperature": 0})
            u = resp["usage"]; usd = u["inputTokens"] * panel.OPUS_IN + u["outputTokens"] * panel.OPUS_OUT
            panel.ledger(member="opus-db", id=batch[0]["id"], n=len(batch), usd=round(usd, 5), tin=u["inputTokens"], tout=u["outputTokens"], status="ok")
            t = resp["output"]["message"]["content"][0]["text"]; j = json.loads(t[t.index("{"): t.rindex("}") + 1])
            got = {int(s["n"]): s for s in j.get("segments", [])}
            with lk:
                for n, r in enumerate(batch, 1):
                    s = got.get(n); fo.write(json.dumps({"id": r["id"], "text": (s or {}).get("transcript"), "confidence": (s or {}).get("confidence")}, ensure_ascii=False) + "\n")
                fo.flush()
            return "ok"
        except Exception as e:
            err = type(e).__name__ + ": " + str(e)[:200]; time.sleep(3 + 5 * k)
    print("ERR", err, flush=True); return "err"
with cf.ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(one, B))
print(json.dumps({"batches": len(B), "ok": res.count("ok"), "err": res.count("err"), "cap": res.count("cap"), "opus_db_usd": round(panel.spent("opus-db"), 2)}))
