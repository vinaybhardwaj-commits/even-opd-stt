"""Round D long-row augmentation (Kannada deletion fix, 12 Dec): training rows were <=~18 s while eval/serving windows are 20-30 s, and the model
under-generates on long windows (kn deletions). This adds CONCATENATED rows of adjacent same-consult segments (same source file, same language,
consult-time gap <= --max-gap s; parts joined with <=2 s silence as the trainer does) spanning --min-s..--max-s s, label = the segments' labels joined in order. Original short rows are all kept (mix).
Rows whose label would exceed --max-tok Whisper tokens are not built (the trainer truncates at 440 tokens, which would teach early EOS).
Languages: all eligible kn/te/hi windows; en sub-sampled at --en-frac.  Counts only on stdout.
usage: concat_rows.py --main D-b/main.jsonl --out D-b/main_cat.jsonl --tok tokenizer.json"""
import argparse, json, random, collections
from tokenizers import Tokenizer
ap = argparse.ArgumentParser()
ap.add_argument("--main"); ap.add_argument("--out"); ap.add_argument("--tok")
ap.add_argument("--min-s", type=float, default=20.0); ap.add_argument("--max-s", type=float, default=29.5); ap.add_argument("--max-gap", type=float, default=30.0)
ap.add_argument("--max-tok", type=int, default=420); ap.add_argument("--en-frac", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); T = Tokenizer.from_file(a.tok); rng = random.Random(a.seed)
M = [json.loads(l) for l in open(a.main) if l.strip()]
G = collections.defaultdict(list)
def eff(cur):
    """audio length the trainer builds: sum of parts + min(2 s, gap) silence between parts (trainer audio())"""
    ps = [p for c in cur for p in c["parts"]]; d = 0.0; prev = None
    for p in ps:
        if prev is not None: d += min(2.0, max(0.0, p["t0"] - prev))
        d += p["t1"] - p["t0"]; prev = p["t1"]
    return d
for r in M:
    # Labels cover only the parts' audio and the trainer joins parts with <=2 s SILENCE (not the real gap audio), so any same-consult
    # sequence is label-consistent; we still require consult order and a bounded consult-time gap for realism.
    if "#" in r["id"] or r.get("dup_of") or not r.get("text") or not r.get("parts"): continue
    ps = r["parts"]
    if any(p.get("t0") is None or p.get("t1") is None for p in ps): continue
    rel = any(p.get("ref") in ("slice", "consult") for p in ps)
    G[("rel" if rel else "abs", r.get("uid"))].append(r)
def key(r): return (r["parts"][0]["path"] if any(p.get("ref") in ("slice", "consult") for p in r["parts"]) else "", r["parts"][0]["t0"], len(r["parts"]))
st = collections.Counter(); new = []
def flush(cur):
    if len(cur) < 2: return
    span = eff(cur)
    if span < a.min_s: return
    L = cur[0]["lang"][:2]
    if L == "en" and rng.random() > a.en_frac: st["en_skipped"] += 1; return
    txt = " ".join(c["text"].strip() for c in cur)
    if len(T.encode(" " + txt).ids) > a.max_tok: st["too_many_tokens"] += 1; return
    new.append({"id": cur[0]["id"] + "+cat%d" % len(cur), "uid": cur[0].get("uid"), "patient_key": cur[0].get("patient_key"), "lang": cur[0]["lang"],
                "dur": round(span, 3), "text": txt, "parts": [p for c in cur for p in c["parts"]], "src": cur[0].get("src"), "split": "train",
                "origin": "concat", "label_src": cur[0].get("label_src", ""), "cat_of": [c["id"] for c in cur]})
    st["cat_" + L] += 1; st["cat_hours_" + L] += span / 3600
for k, rs in G.items():
    rs.sort(key=key); cur = []
    for r in rs:
        if cur:
            same = r["parts"][0]["path"] == cur[-1]["parts"][-1]["path"]; gap = r["parts"][0]["t0"] - cur[-1]["parts"][-1]["t1"]
            if same and gap < -0.05: continue   # overlapping unit (pre-merged '+2' row): skip
            if (same or k[0] == "abs") and gap > a.max_gap or r["lang"] != cur[0]["lang"] or eff(cur + [r]) > a.max_s:
                flush(cur); cur = []
        cur.append(r)
    flush(cur)
with open(a.out, "w") as f:
    for r in M + new: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"rows_in": len(M), "rows_cat": len(new), "rows_out": len(M) + len(new), **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(st.items())}}))
