#!/usr/bin/env python3
"""Build per-consult context prompts for held-out consults. LEAKAGE-SAFE: uses only nextevent-v2 history.jsonl (pre-consult fields) and TRAINING-consult labels."""
import os, sys, json, re, collections
sys.dont_write_bytecode = True
F = os.path.expanduser("~/oc/fable/"); W = F + "whisperft-20261206/"; OUT = F + "whisperft-ctx-20261206/"
from transformers import WhisperTokenizer
tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo")
hold_u = {l.split("\t")[0] for l in open(F + "nextevent-v2-20261205/heldout600.tsv")} - {"consult_uid"}
hold_u2 = {l.strip() for l in open(W + "data/heldout_uids.txt") if l.strip()}
hold_p = {l.strip() for l in open(W + "data/heldout_patients.txt") if l.strip()}
assert len(hold_u) == 600 and hold_u == hold_u2, (len(hold_u), len(hold_u2))
win = [json.loads(l) for l in open(W + "data/heldout_eval.jsonl")]
assert {w["uid"] for w in win} <= hold_u
hist = {}
for l in open(F + "nextevent-v2-20261205/history.jsonl"):
    r = json.loads(l); hist[r["consult_uid"]] = r
assert set(hist) == hold_u, "history uids != held-out uids"
DROPPED = [0]; DROPPED_CUR = True
FORBID = {"rx_uid", "prescription", "drugs_today", "target"}
for r in hist.values():
    assert not (FORBID & set(r)), "same-day prescription field present"
    d0 = r["consult_at"][:10]
    for k in ("prior_medications", "prior_tests", "prior_diagnoses"):
        n = len(r[k]); r[k] = [e for e in r[k] if e["date"] < d0]; DROPPED[0] += n - len(r[k])   # same-day or later entries could be today's prescription: dropped
    # current_medications_120d is built upstream from same-day-or-earlier entries: keep only terms backed by an entry dated before the consult day
    _before = {t for e in r["prior_medications"] for t in e["drugs"]}; n = len(r["current_medications_120d"])
    r["current_medications_120d"] = [t for t in r["current_medications_120d"] if t in _before]; DROPPED[0] += n - len(r["current_medications_120d"])
    for k in ("prior_medications", "prior_tests", "prior_diagnoses"):
        assert all(e["date"] < d0 for e in r[k])
def clean(t): return re.sub(r"\s+", " ", t.strip().lower())
def a1_terms(r):
    seen = []; add = lambda t: (t := clean(t)) and t not in seen and seen.append(t)
    for t in r["current_medications_120d"]: add(t)
    for e in sorted(r["prior_medications"], key=lambda e: e["date"], reverse=True):
        for t in e["drugs"]: add(t)
    for e in sorted(r["prior_diagnoses"], key=lambda e: e["date"], reverse=True):
        for t in e["dx"]: add(t)
    for e in sorted(r["prior_tests"], key=lambda e: e["date"], reverse=True):
        for t in e["tests"]: add(t)
    return seen
_tl = {}
def tl(t):
    if t not in _tl: _tl[t] = len(tok.encode(", " + t, add_special_tokens=False))
    return _tl[t]
def fit(terms, cap):
    out = []; n = 0
    for t in terms:
        if n + tl(t) > cap - 2: continue
        out.append(t); n += tl(t)
    s = ", ".join(out)
    while out and len(tok.get_prompt_ids(s)) - 1 > cap: out.pop(); s = ", ".join(out)
    return s
# training-only frequent EHRC prescription terms
SKIPPED = [0]; cnt = collections.Counter(); nuse = 0
for l in open(F + "labelrun-v2-20261205/labels.jsonl"):
    r = json.loads(l)
    if r["role"] != "signed" or r["type"] != "drug": continue
    if r["consult_uid"] in hold_u or r["patient_key"] in hold_p: SKIPPED[0] += 1; continue   # exclude held-out consults and patients
    assert r["consult_uid"] not in hold_u and r["patient_key"] not in hold_p
    cnt[clean(re.sub(r"\(.*?\)", " ", r["term"]))] += 1; nuse += 1
top200 = [t for t, _ in cnt.most_common(200)]
P = {}; n1 = n2 = 0; lens1 = []; lens2 = []
for u in sorted(hold_u):
    t1 = a1_terms(hist[u]); a1 = fit(t1, 60)
    rest = [t for t in top200 if t not in set(t1)]
    a2 = a1 + (", " if a1 else "") + fit(rest, 223 - (len(tok.get_prompt_ids(a1)) if a1 else 0) - 3)
    P[u] = {"a1": a1, "a2": a2}; lens1.append(len(tok.get_prompt_ids(a1)) - 1 if a1 else 0); lens2.append(len(tok.get_prompt_ids(a2)) - 1 if a2 else 0)
    assert lens1[-1] <= 60 and lens2[-1] <= 223
json.dump(P, open(OUT + "out/prompts.json", "w"), indent=0)
json.dump({"top200": top200, "train_signed_drug_rows": nuse}, open(OUT + "out/top200.json", "w"))
print("dropped same-day-or-later history entries:", DROPPED[0]); print("train-label rows skipped as held-out:", SKIPPED[0]); print("PROMPTS_OK consults", len(P), "empty A1", sum(1 for u in P if not P[u]["a1"]), "mean A1 tok %.1f max %d" % (sum(lens1) / len(lens1), max(lens1)), "mean A2 tok %.1f max %d" % (sum(lens2) / len(lens2), max(lens2)), "train terms", len(cnt))
