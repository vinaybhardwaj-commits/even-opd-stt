#!/usr/bin/env python3
"""Score context-prompt variants on held-out English windows: WER, clinical recall (tm2 matcher + old scorer), decoy hallucination rate; consult-level bootstrap 95% CIs.
usage: score_ctx.py [NAME=hyps.jsonl ...] [--out PREFIX]   default variants: ft_a0 ft_a1 ft_a2 base_a1 from out/ ; PREFIX default out/ctx_results (writes .md and .json)
Held-out only (asserted). Reference text = Saaras v4 English text in heldout_eval.jsonl. No transcript text is written."""
import os, sys, json, re, random, collections
sys.dont_write_bytecode = True
X = os.path.expanduser("~/oc/fable/whisperft-ctx-20261206/"); Hd = os.path.expanduser("~/oc/fable/whisperft-20261206/"); F = os.path.expanduser("~/oc/fable/")
sys.path.insert(0, F + "termmetrics-v2-20261206"); sys.path.insert(0, Hd + "scripts")
import tm2
from tm2 import Words, variants, score_variants, decide, toks, dfreq, FORMS, TAILS, vkeys
import jiwer
from rapidfuzz import fuzz
from transformers import WhisperTokenizer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
args = sys.argv[1:]; OUTP = X + "out/ctx_results"
if "--out" in args: i = args.index("--out"); OUTP = args[i + 1]; del args[i:i + 2]
EXC = set()
if "--exclude-ids" in args:
    i = args.index("--exclude-ids"); EXC = {x[0] for x in json.load(open(args[i + 1]))}; del args[i:i + 2]   # windows whose audio overlaps a training window (lb-refute-data F1)
eng = {}
for a in args:
    k, p = a.split("=", 1); eng[k] = p
if not eng:
    eng = {k: X + "out/%s.jsonl" % k for k in ("ft_a0", "ft_a1", "ft_a2", "base_a1")}
eng = {k: p for k, p in eng.items() if os.path.exists(p)}
tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo"); norm = EnglishTextNormalizer(tok.english_spelling_normalizer)
hold = {r["consult_uid"] for r in tm2.tsv(tm2.NV2 + "heldout600.tsv")}
W = [json.loads(l) for l in open(Hd + "data/heldout_eval.jsonl") if l.strip()]
assert all(o["uid"] in hold for o in W), "non-held-out window"
byu = collections.defaultdict(list)
for o in W: byu[o["uid"]].append(o)
hyps = {}
for k, p in eng.items():
    hyps[k] = {}
    for l in open(p):
        if l.strip(): r = json.loads(l); assert r["id"].rsplit("_", 1)[0] in hold; hyps[k][r["id"]] = r["hyp"]
# common windows: every variant decoded the window (fair comparison)
common = set.intersection(*[set(h) for h in hyps.values()]) if hyps else set()
common &= {o["id"] for o in W}
common -= EXC
uids = sorted({o["uid"] for o in W if o["id"] in common})
# ---- labels (tm2 format) and old-scorer positives
labs = collections.defaultdict(list)
for l in open(F + "heldout-labels-20261205/merged_labels.jsonl"):
    r = json.loads(l)
    if r["consult_uid"] in hold and r.get("complete") and not r.get("canary_hit"): labs[r["consult_uid"]].append(r)
POS_OLD = [p for p in json.load(open(Hd + "data/heldout_pos_in_english.json")) if p["uid"] in set(uids)]
GENERIC = {"blood", "urine", "xray", "ray", "scan", "function", "pressure", "sugar", "report", "routine", "complete", "count", "profile", "test", "tests", "tb", "mri", "ct", "usg", "candid", "omit", "pan", "examination", "serum", "level", "total"}
def generic(term):
    tk = [x.lower() for x in toks(term) if x.lower() not in FORMS and x.lower() not in TAILS]
    return (not tk) or all(x in GENERIC or dfreq(x) >= tm2.DF_STOP for x in tk)   # stop-list: generic/common words
def negok(r):
    V = variants({"term": r["term"], "heard_as": "", "aliases": []})
    return bool(V) and len(vkeys(V[0])[0]) >= 5 and not generic(r["term"])      # >=5 chars, not on stop-list
POS = []; NEG = []
for u in uids:
    for r in labs[u]:
        tu = r["train_use"]
        if tu == "positive" and r["t_sec"] is not None and any(toks(r["term"])):
            V = variants(r, True, True)
            if V: POS.append((u, r, V))
        elif tu in ("negative", "negative_confirmed") and toks(r["term"]) and negok(r):
            V = variants(r, True, True)
            if V: NEG.append((u, r, V))
# ---- timed words per engine x consult (tm2 convention: words spread evenly over the window's s0..s1)
def timed(e, u):
    out = []
    for o in byu[u]:
        h = hyps[e].get(o["id"]) if o["id"] in common else None
        if not h: continue
        ws = h.split(); d = (o["s1"] - o["s0"]) / len(ws)
        for i, w in enumerate(ws):
            rm = tm2.roman(w)
            if rm: out.append((o["s0"] + (i + 0.5) * d, rm, w))
    return out
def old_found(term, words, lo, hi):
    t = re.sub(r"\(.*?\)", " ", term); tw = [tm2.roman(x) for x in re.findall(r"[A-Za-z]{3,}", t)]; tw = [x for x in tw if x]
    if not tw: return None
    key = "".join(tw); n = len(tw); ws = [w for tm, w, _ in words if lo <= tm <= hi]; best = 0
    for k in range(max(1, n - 1), n + 2):
        for a in range(0, max(1, len(ws) - k + 1)): best = max(best, fuzz.ratio(key, "".join(ws[a:a + k])))
    return best >= 72
per = {e: {u: {"werE": 0, "werN": 0, "tm": [0, 0], "old": [0, 0], "dec": [0, 0]} for u in uids} for e in hyps}
for e in hyps:
    for o in W:
        if o["id"] not in common: continue
        r = norm(o["text"]).strip()
        if not r: continue
        h = norm(hyps[e][o["id"]] or "").strip(); n = len(r.split())
        err = n if not h else (lambda x: x.substitutions + x.insertions + x.deletions)(jiwer.process_words(r, h))
        per[e][o["uid"]]["werE"] += err; per[e][o["uid"]]["werN"] += n
    for u in uids:
        wd = Words(timed(e, u)); tw = timed(e, u)
        for (uu, r, V) in POS:
            if uu != u: continue
            lo, hi = r["t_sec"] - 20, r["t_sec"] + 20
            per[e][u]["tm"][1] += 1; per[e][u]["tm"][0] += int(bool(decide(score_variants(V, wd, lo, hi))))
        for p in POS_OLD:
            if p["uid"] != u: continue
            f = old_found(p["term"], tw, p["t_sec"] - 20, p["t_sec"] + 20)
            if f is None: continue
            per[e][u]["old"][1] += 1; per[e][u]["old"][0] += int(f)
        for (uu, r, V) in NEG:
            if uu != u: continue
            per[e][u]["dec"][1] += 1; per[e][u]["dec"][0] += int(bool(decide(score_variants(V, wd))))
def agg(e, us, k):
    if k == "wer": return sum(per[e][u]["werE"] for u in us) / max(1, sum(per[e][u]["werN"] for u in us))
    return sum(per[e][u][k][0] for u in us) / max(1, sum(per[e][u][k][1] for u in us))
def boot(fn, n=1000):
    rnd = random.Random(7); d = []
    for _ in range(n): d.append(fn([rnd.choice(uids) for _ in uids]))
    d.sort(); return [round(d[int(0.025 * n)], 4), round(d[int(0.975 * n) - 1], 4)]
METR = [("wer", "WER"), ("tm", "recall_tm2"), ("old", "recall_old"), ("dec", "decoy_halluc")]
base_name = "ft_a0" if "ft_a0" in hyps else next(iter(hyps), None)
res = {"excluded_windows": len(EXC), "consults": len(uids), "windows": len(common), "positives_tm2": len(POS), "positives_old": len(POS_OLD), "decoys": len(NEG), "variants": {}, "reference_variant": base_name}
for e in hyps:
    v = {}
    for k, nm in METR:
        v[nm] = {"value": round(agg(e, uids, k), 4), "ci95": boot(lambda s, e=e, k=k: agg(e, s, k))}
        if e != base_name:
            v[nm]["delta_vs_" + base_name] = {"value": round(agg(e, uids, k) - agg(base_name, uids, k), 4), "ci95": boot(lambda s, e=e, k=k: agg(e, s, k) - agg(base_name, s, k))}
    res["variants"][e] = v
json.dump(res, open(OUTP + ".json", "w"), indent=1)
L = ["# Context-prompt results (held-out English windows: %d consults, %d windows; tm2 positives %d, old-scorer positives %d, decoys %d)" % (len(uids), len(common), len(POS), len(POS_OLD), len(NEG)), "",
     "Bootstrap over consults (1000 resamples), 95%% CI. Delta columns are paired vs %s." % base_name, "", "| variant | " + " | ".join(n for _, n in METR) + " |", "|---|" + "---|" * len(METR)]
for e, v in res["variants"].items():
    L.append("| %s | " % e + " | ".join("%.3f %s" % (v[n]["value"], v[n]["ci95"]) for _, n in METR) + " |")
L += ["", "| variant | " + " | ".join("Δ" + n for _, n in METR) + " |", "|---|" + "---|" * len(METR)]
for e, v in res["variants"].items():
    if e != base_name: L.append("| %s | " % e + " | ".join("%+.3f %s" % (v[n]["delta_vs_" + base_name]["value"], v[n]["delta_vs_" + base_name]["ci95"]) for _, n in METR) + " |")
open(OUTP + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("SCORE_DONE")
