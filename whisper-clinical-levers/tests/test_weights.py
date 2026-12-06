"""Unit test: clinical-weight tokens land on the right tokens for 3 real training examples (prints a per-token table). Run: venv python -B tests/test_weights.py"""
import sys, os, json, re
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from clinw import term_list, span_weights, char_spans
from transformers import WhisperTokenizerFast
H = os.path.expanduser("~/oc/fable/whisperft-20261206/")
tok = WhisperTokenizerFast.from_pretrained("openai/whisper-large-v3-turbo")
tr = [json.loads(l) for l in open(H + "data/train_final.jsonl")]
cand = [r for r in tr if term_list(r) and char_spans(r["text"], term_list(r))]
print("training windows with a matched clinical span: %d / %d" % (len(cand), len(tr)))
# pick 3 distinct types of example: single-token-ish drug, multiword dx/test, term with a mid-sentence position
pick = []; seen = set()
for r in cand:
    k = next(a["type"] for a in r["labs"] if a.get("term") in term_list(r) or a.get("key") in term_list(r)) if True else None
    if k not in seen and len(r["text"]) < 400: seen.add(k); pick.append(r)
    if len(pick) == 3: break
assert len(pick) == 3, "need 3 examples"
for r in pick:
    terms = term_list(r); ids, w = span_weights(tok, r["text"], terms, 3.0)
    assert len(ids) == len(w) and ids == tok.encode(" " + r["text"].strip(), add_special_tokens=False)
    spans = char_spans(r["text"].strip(), terms); dec = [tok.decode([i]) for i in ids]
    print("\nterms:", terms); print("text :", r["text"][:300])
    print("weighted tokens:", [(d, x) for d, x in zip(dec, w) if x != 1.0])
    # (1) every matched span is covered by weighted tokens, (2) every weighted token overlaps a span, (3) weighted decode contains the term
    cat = "".join(dec); pos = 0; cover = [0] * (len(r["text"].strip()) + 1)
    for d, x in zip(dec, w):
        a = pos; pos += len(d)
        if x != 1.0:
            ca, cb = max(0, a - 1), pos - 1
            assert any(ca < sb and cb > sa for sa, sb in spans), ("weighted token off-span", d)
            for c in range(max(0, ca), min(cb, len(cover))): cover[c] = 1
    assert cat == " " + r["text"].strip(), "token offsets do not reassemble text"
    for sa, sb in spans: assert all(cover[c] for c in range(sa, sb)), ("span not fully weighted", r["text"][sa:sb])
    wtxt = "".join(d for d, x in zip(dec, w) if x != 1.0).lower()
    assert any(t.lower().replace(" ", "") in wtxt.replace(" ", "") for t in terms), "weighted tokens do not contain a term"
    n_w = sum(1 for x in w if x != 1.0); assert 0 < n_w < len(w)
    print("PASS: %d of %d tokens weighted x3" % (n_w, len(w)))
print("\nTEST_OK")
