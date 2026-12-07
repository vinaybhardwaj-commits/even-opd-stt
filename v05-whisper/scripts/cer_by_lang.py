#!/usr/bin/env python3
"""usage: cer_by_lang.py TXDIR OUT.json  -- CER and WER of a consult decode (TXDIR/<uid>.json, ft_tx format) against the Saaras v4 transcript of the same consult (heldout600.tsv saaras_path, else saarasfill), by language of the consult, micro-averaged over consults
present in TXDIR; also reports the same for the consults where Saaras exists only. Text normalised: NFC, lowercase, punctuation/symbols to space. Held-out only. Needs rapidfuzz (whisperft venv). No text is written."""
import sys, os, json, re, unicodedata, collections
sys.dont_write_bytecode = True
F = os.path.expanduser("~/oc/fable/"); sys.path.insert(0, F + "termmetrics-v2-20261206")
import tm2
from rapidfuzz.distance import Levenshtein as Lv
txdir, out = sys.argv[1:3]
H = {r["consult_uid"]: r for r in tm2.tsv(tm2.NV2 + "heldout600.tsv")}
def norm(t): t = unicodedata.normalize("NFC", t).lower(); t = "".join(" " if unicodedata.category(c)[0] in "PSC" and c != "'" else c for c in t); return re.sub(r"\s+", " ", t).strip()
agg = collections.defaultdict(lambda: [0, 0, 0, 0, 0])   # char_err, char_ref, word_err, word_ref, n
for fn in sorted(os.listdir(txdir)):
    if not fn.endswith(".json"): continue
    u = fn[:-5]
    if u not in H: continue
    p = tm2.engine_path("saaras_fill", u, H)
    if not p: continue
    ref = norm(" ".join(s["text"] for s in sorted(tm2.saaras_segs(p), key=lambda s: s["start"]))); hyp = norm(" ".join(s["text"] for s in json.load(open(os.path.join(txdir, fn)))["segments"]))
    if not ref: continue
    lg = H[u]["lang"].split("-")[0]
    for k in (lg, "ALL"):
        a = agg[k]; a[0] += Lv.distance(ref, hyp); a[1] += len(ref); a[2] += Lv.distance(ref.split(), hyp.split()); a[3] += len(ref.split()); a[4] += 1
res = {k: {"consults": v[4], "cer": v[0] / max(1, v[1]), "wer": v[2] / max(1, v[3])} for k, v in sorted(agg.items())}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
