"""Clinical-term loss weights: locate corrected terms by case-insensitive substring match in the target text and weight the overlapping BPE tokens."""
import re
GOOD = ("already_correct", "replaced_term_span", "replaced_heard_with_canonical", "heard_in_text_kept")
def term_list(r):
    """corrected clinical terms for one training window (labelled, resolved), longest first; terms < 3 chars dropped"""
    out = set()
    for a in r.get("labs") or []:
        if a.get("status") not in GOOD: continue
        for t in (a.get("term"), a.get("key")):
            if not t: continue
            for v in (t, re.sub(r"\(.*?\)", " ", t)):
                v = re.sub(r"\s+", " ", v).strip()
                if len(v) >= 3: out.add(v)
    return sorted(out, key=lambda x: (-len(x), x))
def char_spans(text, terms):
    sp = []
    low = text.lower()
    for t in terms:
        tl = t.lower(); i = low.find(tl)
        while i >= 0: sp.append((i, i + len(tl))); i = low.find(tl, i + 1)
    return sp
def span_weights(ftok, text, terms, w):
    """-> ids, weights for encode(' ' + text.strip()); a token gets weight w if its character range overlaps a matched term span"""
    text = text.strip(); s = " " + text
    e = ftok(s, add_special_tokens=False, return_offsets_mapping=True)
    sp = [(a + 1, b + 1) for a, b in char_spans(text, terms)]
    ws = [float(w) if any(ta < b and tb > a for a, b in sp) and tb > ta else 1.0 for ta, tb in e["offset_mapping"]]
    # offsets of a token include its leading space; a token that is only the space before the term must not count
    ws = [wt if (wt == 1.0 or not s[ta:tb].strip() == "") else 1.0 for wt, (ta, tb) in zip(ws, e["offset_mapping"])]
    return e["input_ids"], ws
