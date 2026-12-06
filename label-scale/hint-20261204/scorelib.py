"""Scoring for the hint experiment. Spoken-drug recall = scorer v2 of ~/wt/stt-labels-v2/score2.py (imported unchanged). Insertions and bootstrap are defined here."""
import hl
from hl import *
import numpy as np
from score2 import boot as _boot

def words_from_text(text):
    out = []
    for tok in (text or "").split():
        c = clean_tok(tok)
        if c: out.append(c)
    return out
def wc_set(ws):
    return list({cmp_form(w) for w in ws if len(w) >= 3})
def recall_counts(ents, meds, ws):
    """(found, total) over unique heard drug entities, scorer v2"""
    wc = wc_set(ws)
    return sum(v2_found(e, meds, wc) for e in ents), len(ents)
def reference_aliases(ents, meds):
    """every token the reference supports: own tokens of each heard entity + brand/generic tokens of the Rx med it maps to"""
    s = set()
    for e in ents: s |= set(aliases(e, meds))
    return s
def insertion_stats(hint_tokens, ents, meds, ws):
    """(n_inserted, n_unsupported, which): unsupported = distinct hint tokens the reference does not support (spoken-drug aliases); inserted = unsupported ones present in the transcript."""
    wc = wc_set(ws); ref = reference_aliases(ents, meds); n = 0; uns = 0; which = []
    for h in dict.fromkeys(hint_tokens):
        hc = cmp_form(h)
        if any(tmatch(hc, cmp_form(r)) for r in ref): continue
        uns += 1
        if any(tmatch(w, hc) for w in wc): n += 1; which.append(h)
    return n, uns, which
def insertions(hint_tokens, ents, meds, ws):
    """hint tokens present in the transcript (scorer-v2 matcher) but NOT supported by the spoken-drug reference."""
    n, _, which = insertion_stats(hint_tokens, ents, meds, ws); return n, which
def paired_boot(num_a, num_b, den, B=2000, seed=7):
    return _boot(num_a, num_b, den, B=B, seed=seed)
def mean_boot(x, y, B=2000, seed=7):
    """paired bootstrap (consult resampling) of mean(x)-mean(y)"""
    rng = np.random.default_rng(seed); x = np.asarray(x, float); y = np.asarray(y, float); n = len(x); idx = rng.integers(0, n, (B, n))
    ds = x[idx].mean(1) - y[idx].mean(1)
    return {"delta": float(x.mean() - y.mean()), "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]}
