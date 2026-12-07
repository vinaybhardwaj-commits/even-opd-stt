#!/usr/bin/env python3
"""Consult-level clinical-term scoring of a v0.5 decode with the FROZEN tm2 matcher (termmetrics-v2-20261206, imported read-only; same loop as run_v2.py, same label file).
usage: score_v05.py TXDIR NAME [--ref saaras_fill] [--out FILE.json] [--stand-in ENGINE]   TXDIR holds <consult_uid>.json ({"segments":[...]}).
Reports (consult-level bootstrap, B=2000): tm2 recall overall and by type, FIR on non-decoy and decoy negatives, for NAME and the reference engine (default Saaras v4 filled), paired diff NAME-ref.
Held-out only (asserted). Only consults present in TXDIR and with the reference transcript are scored. No transcript text is written."""
import sys, os, json, collections
sys.dont_write_bytecode = True
F = os.path.expanduser("~/oc/fable/"); sys.path.insert(0, F + "termmetrics-v2-20261206")
import numpy as np, tm2
from tm2 import *
args = sys.argv[1:]; txdir, name = args[0], args[1]; ref = "saaras_fill"; out = None
if "--ref" in args: ref = args[args.index("--ref") + 1]
if "--out" in args: out = args[args.index("--out") + 1]
_ep = tm2.engine_path
def engine_path(e, u, H):
    if e == name: p = "%s/%s.json" % (txdir, u); return p if os.path.exists(p) else None
    return _ep(e, u, H)
tm2.engine_path = engine_path; globals()["engine_path"] = engine_path
H = {r["consult_uid"]: r for r in tsv(NV2 + "heldout600.tsv")}; held = set(H)
labs = collections.defaultdict(list)
for l in open(FABLE + "heldout-labels-20261205/merged_labels.jsonl"):
    r = json.loads(l)
    if r["consult_uid"] in held and r.get("complete") and not r.get("canary_hit"): labs[r["consult_uid"]].append(r)
ENG = [ref, name]; common = [u for u in labs if all(engine_path(e, u, H) for e in ENG)]
assert all(u in held for u in common); print("consults scored", len(common), flush=True)
GENERIC = {"blood", "urine", "xray", "ray", "scan", "function", "pressure", "sugar", "report", "routine", "complete", "count", "profile", "test", "tests", "tb", "mri", "ct", "usg", "candid", "omit", "pan", "examination", "serum", "level", "total"}   # copied from run_v2.py
def generic(term):
    tk = [x.lower() for x in toks(term) if x.lower() not in FORMS and x.lower() not in TAILS]
    return (not tk) or all(x in GENERIC or dfreq(x) >= DF_STOP for x in tk)
def negok(r):
    V0 = variants({"term": r["term"], "heard_as": "", "aliases": []}); k = vkeys(V0[0])[0] if V0 else ""; return len(k) >= 5 and not generic(r["term"])
rows = []
for u in common:
    W = {e: Words(load_words(e, u, H)) for e in ENG}
    for r in labs[u]:
        tu = r["train_use"]
        if tu == "positive":
            if r["t_sec"] is None or not any(len(x) >= 1 for x in toks(r["term"])): continue
            V = variants(r, True, True)
            if not V: continue
            lo, hi = r["t_sec"] - 20, r["t_sec"] + 20; rows.append({"uid": u, "kind": "pos", "type": r["type"], "m": {e: bool(decide(score_variants(V, W[e], lo, hi))) for e in ENG}})
        elif tu in ("negative", "negative_confirmed"):
            if not any(len(x) >= 1 for x in toks(r["term"])): continue
            V = variants(r, True, True)
            if V: rows.append({"uid": u, "kind": "neg", "role": r["role"], "ok": bool(negok(r)), "m": {e: bool(decide(score_variants(V, W[e]))) for e in ENG}})
uids = sorted(common); ui = {u: i for i, u in enumerate(uids)}; n = len(uids); rng = np.random.default_rng(7); IDX = rng.integers(0, n, size=(2000, n))
def arr(sel, e):
    a = np.zeros(n); b = np.zeros(n)
    for r in rows:
        if sel(r): b[ui[r["uid"]]] += 1; a[ui[r["uid"]]] += r["m"][e]
    return a, b
def boot(a, b):
    p = a.sum() / max(1, b.sum()); x = np.where(b[IDX].sum(1) > 0, a[IDX].sum(1) / np.maximum(b[IDX].sum(1), 1), np.nan); lo, hi = np.nanpercentile(x, [2.5, 97.5]); return [float(p), float(lo), float(hi), int(b.sum())]
pos = lambda r: r["kind"] == "pos"; res = {"consults": n, "engines": ENG}
for e in ENG:
    res[e] = {"recall": boot(*arr(pos, e)), "by_type": {t: boot(*arr(lambda r, t=t: pos(r) and r["type"] == t, e)) for t in ("drug", "dx", "test", "proc")},
              "fir_nondecoy": boot(*arr(lambda r: r["kind"] == "neg" and r["ok"] and r["role"] != "decoy", e)), "fir_decoy": boot(*arr(lambda r: r["kind"] == "neg" and r["ok"] and r["role"] == "decoy", e))}
a1, b1 = arr(pos, name); a2, b2 = arr(pos, ref); x = a1[IDX].sum(1) / np.maximum(b1[IDX].sum(1), 1) - a2[IDX].sum(1) / np.maximum(b2[IDX].sum(1), 1)
res["paired_recall_%s_minus_%s" % (name, ref)] = [float(a1.sum() / b1.sum() - a2.sum() / b2.sum()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
print(json.dumps(res, indent=1)); 
if out: json.dump(res, open(out, "w"), indent=1)
