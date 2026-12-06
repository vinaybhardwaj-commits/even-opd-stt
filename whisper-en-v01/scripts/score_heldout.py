#!/usr/bin/env python3
"""Held-out scoring on English windows: WER vs Saaras v4 English text and clinical-term recall (term_metrics logic, vowel-sign-fixed romanisation,
fuzzy ratio >= 72 within +-20 s of t_sec, hypothesis words restricted to the English reference windows) for base, fine-tuned (best/final) and the Mini router transcripts.
usage: score_heldout.py ENGINE=hyps.jsonl [ENGINE=hyps.jsonl ...]   (mini and mini_whisper are added automatically)"""
import os, sys, json, re, unicodedata, random, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wlib import *
import jiwer
from rapidfuzz import fuzz
from transformers import WhisperTokenizer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
try:
    from aksharamukha import transliterate
except Exception:
    transliterate = None
tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo"); norm = EnglishTextNormalizer(tok.english_spelling_normalizer)
W = [json.loads(l) for l in open(H + "data/heldout_eval.jsonl")]
POS = json.load(open(H + "data/heldout_pos_in_english.json"))
eng = {}
for a in sys.argv[1:]:
    k, p = a.split("=", 1); eng[k] = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(p)}
SC = [(0x0C80, 0x0CFF, "Kannada"), (0x0900, 0x097F, "Devanagari"), (0x0C00, 0x0C7F, "Telugu"), (0x0B80, 0x0BFF, "Tamil")]
def roman(w):
    if re.search(r"[A-Za-z]", w): return re.sub(r"[^a-z]", "", w.lower())
    if transliterate is None: return ""
    for lo, hi, nm in SC:
        if any(lo <= ord(c) <= hi for c in w):
            s = transliterate.process(nm, "ISO", w)
            return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode())
    return ""
# ---- Mini router transcripts -> timed words
def mini_words(uid, whisper_only):
    p = NV1 + "mini_tx/%s.json" % uid
    if not os.path.exists(p): return None
    segs = json.load(open(p)).get("segments", []); out = []
    for s in segs:
        if whisper_only and s.get("engine") != "whisper": continue
        ws = (s.get("text") or "").split()
        if not ws: continue
        d = (s["end"] - s["start"]) / len(ws)
        for i, w in enumerate(ws): out.append((s["start"] + (i + 0.5) * d, w))
    return out
byu = collections.defaultdict(list)
for o in W: byu[o["uid"]].append(o)
mini_cache = {}
for u in byu:
    if byu[u][0]["has_mini"]:
        mini_cache[u] = {"mini": mini_words(u, False), "mini_whisper": mini_words(u, True)}
def mini_hyp(o, kind):
    ws = mini_cache.get(o["uid"], {}).get(kind)
    if ws is None: return None
    return " ".join(w for t, w in ws if o["s0"] - 0.0 <= t < o["s1"] + 0.0)
hyps = dict(eng)
for kind in ("mini", "mini_whisper"):
    hyps[kind] = {o["id"]: mini_hyp(o, kind) for o in W if o["has_mini"] and mini_hyp(o, kind) is not None}
def counts(ref, hy):
    r = norm(ref).strip()
    if not r: return None
    h = norm(hy or "").strip()
    if not h: return (0, 0, len(r.split()), len(r.split()))
    o = jiwer.process_words(r, h); return (o.substitutions, o.insertions, o.deletions, len(r.split()))
def wer_set(ids, e, by_consult=False):
    S = I = D = N = 0; per = collections.defaultdict(lambda: [0, 0])
    for o in W:
        if o["id"] not in ids or o["id"] not in hyps[e]: continue
        c = counts(o["text"], hyps[e][o["id"]])
        if c is None: continue
        S += c[0]; I += c[1]; D += c[2]; N += c[3]; per[o["uid"]][0] += c[0] + c[1] + c[2]; per[o["uid"]][1] += c[3]
    return ((S + I + D) / max(1, N), per, (S, I, D, N))
def boot(per_a, per_b, n=1000):
    us = [u for u in per_a if u in per_b]; rnd = random.Random(1); d = []
    for _ in range(n):
        s = [rnd.choice(us) for _ in us]
        ea = sum(per_a[u][0] for u in s); na = sum(per_a[u][1] for u in s); eb = sum(per_b[u][0] for u in s); nb = sum(per_b[u][1] for u in s)
        d.append(ea / max(1, na) - eb / max(1, nb))
    d.sort(); return d[int(0.025 * n)], d[int(0.975 * n)]
def found(term, words, lo, hi):
    t = re.sub(r"\(.*?\)", " ", term); tw = [roman(x) for x in re.findall(r"[A-Za-z]{3,}", t)]; tw = [x for x in tw if x]
    if not tw: return None
    key = "".join(tw); n = len(tw); ws = [w for tm, w in words if lo <= tm <= hi]; best = 0
    for k in range(max(1, n - 1), n + 2):
        for a in range(0, max(1, len(ws) - k + 1)):
            best = max(best, fuzz.ratio(key, "".join(ws[a:a + k])))
    return best >= 72
def timed_words(e, uid):
    out = []
    if e in ("mini", "mini_whisper"):
        ws = mini_cache.get(uid, {}).get(e)
        if ws is None: return None
        spans = [(o["s0"] - 0.5, o["s1"] + 0.5) for o in byu[uid]]
        for tm, w in ws:
            if any(a <= tm <= b for a, b in spans):
                r = roman(re.sub(r"[^\wऀ-ൿ]", "", w))
                if r: out.append((tm, r))
        return out
    for o in byu[uid]:
        h = hyps[e].get(o["id"])
        if h is None: return None
        ws = h.split()
        if not ws: continue
        d = (o["s1"] - o["s0"]) / len(ws)
        for i, w in enumerate(ws):
            r = roman(re.sub(r"[^\wऀ-ൿ]", "", w))
            if r: out.append((o["s0"] + (i + 0.5) * d, r))
    return out
res = {}
sets = {"all_english_windows": {o["id"] for o in W}, "consults_with_mini": {o["id"] for o in W if o["has_mini"]}}
for sn, ids in sets.items():
    res[sn] = {"windows": len(ids), "hours": round(sum(o["dur"] for o in W if o["id"] in ids) / 3600, 2), "engines": {}}
    pers = {}
    for e in hyps:
        w, per, c = wer_set(ids, e)
        if not c[3] or len([1 for o in W if o["id"] in ids and o["id"] in hyps[e]]) < 0.5 * len(ids): continue
        pers[e] = per; res[sn]["engines"][e] = {"wer": round(w, 4), "S_I_D_N": c, "windows_scored": len([1 for o in W if o["id"] in ids and o["id"] in hyps[e]])}
    for e in list(res[sn]["engines"]):
        if e != "base" and "base" in pers and e in pers:
            lo, hi = boot(pers[e], pers["base"]); res[sn]["engines"][e]["wer_minus_base_ci95"] = [round(lo, 4), round(hi, 4)]
    # clinical recall on the same set of consults
    uids = {o["uid"] for o in W if o["id"] in ids}
    for e in list(res[sn]["engines"]):
        tp = pos = 0; byt = collections.defaultdict(lambda: [0, 0])
        for p in POS:
            if p["uid"] not in uids: continue
            tw = timed_words(e, p["uid"])
            if tw is None: continue
            f = found(p["term"], tw, p["t_sec"] - 20, p["t_sec"] + 20)
            if f is None: continue
            pos += 1; tp += int(f); byt[p["type"]][0] += int(f); byt[p["type"]][1] += 1
        res[sn]["engines"][e]["clin_recall"] = round(tp / max(1, pos), 4); res[sn]["engines"][e]["clin_positives"] = pos
        res[sn]["engines"][e]["clin_by_type"] = {k: [v[0], v[1]] for k, v in byt.items()}
os.makedirs(H + "out", exist_ok=True)
json.dump(res, open(H + "out/heldout_results.json", "w"), indent=1)
L = []
for sn, r in res.items():
    L.append("### %s (%d windows, %.1f h; reference = Saaras v4 English text)" % (sn, r["windows"], r["hours"])); L.append("")
    L.append("| engine | WER | WER minus base (95% CI, consult bootstrap) | clinical recall | positives |"); L.append("|---|---|---|---|---|")
    for e, x in r["engines"].items():
        L.append("| %s | %.4f | %s | %.3f | %d |" % (e, x["wer"], x.get("wer_minus_base_ci95", "-"), x["clin_recall"], x["clin_positives"]))
    L.append("")
open(H + "out/heldout_results.md", "w").write("\n".join(L)); print("\n".join(L)); print("SCORE_DONE")
