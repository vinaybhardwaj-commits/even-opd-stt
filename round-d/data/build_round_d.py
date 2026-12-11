"""Build the Round D D-a manifests from the v0.6 manifests (full_prod_c3) plus the MMS_FA/Silero output of align_split_modal.py.
No audio is read here; every output row points into the same audio files with ref:'slice' parts, so train_v06.read() loads it unchanged.

Steps
 1. Rows <= MAXSEG s are kept as they are. Longer rows are cut at inter-word pauses into segments <= MAXSEG s
    (best pause in the last part of the window; pauses outside Silero speech are preferred). Rows whose mean alignment
    probability is < MIN_SCORE are dropped (label probably does not match audio).
 2. Empty rows: pauses >= 2 s with no aligned word and no Silero speech become text "" rows (1-4 s), sampled to EMPTY_FRAC of rows.
 3. Targets: numfmt.normalize (digits, decimals, units, 1-0-1 schedules). Telugu rows must be in Telugu script (rows in Kannada script are dropped and counted).
 4. te and kn rows are upweighted 1.5x by deterministically duplicating 50% of them (id suffix '#w2').
 5. External Kannada stays a separate manifest; the trainer caps it with ext_frac (config: 0.12, hard cap 0.15).
 6. Held-out consult uids (frozen eval set) are excluded from every split.
usage: build_round_d.py --c3 DIR --align 'GLOB' --heldout heldout_v1.jsonl --out DIR"""
import argparse, collections, glob, hashlib, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serve"))
import numfmt
MAXSEG, MINSEG, MIN_SCORE, EMPTY_FRAC, PAD = 20.0, 1.0, 0.05, 0.06, 0.12
TE, KN = (0x0C00, 0x0C7F), (0x0C80, 0x0CFF)

def h01(s): return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
def share(t, rng):
    ind = [c for c in t if 0x0900 <= ord(c) <= 0x0DFF and c.isalpha()]
    return (sum(rng[0] <= ord(c) <= rng[1] for c in ind) / len(ind)) if ind else None
def in_vad(t, vad): return any(a <= t <= b for a, b in vad)

def to_parts(r, mp, a, b):
    """concat-time [a,b] -> slice parts in file time, via align map entries (concat_start, concat_end, part_idx, file_offset)."""
    out = []
    for cs, ce, j, off in mp:
        lo, hi = max(a, cs), min(b, ce)
        if hi - lo < 0.05: continue
        out.append({"path": r["parts"][j]["path"], "t0": round(off + lo - cs, 3), "t1": round(off + hi - cs, 3), "ref": "slice"})
    return out

def cut(r, al):
    w, vad, mp, dur = al["words"], al.get("vad") or [], al["map"], al["dur"]
    words = r["text"].split()
    if len(words) != len(w): return None, "word_count_mismatch"
    segs, i, n = [], 0, len(w)
    while i < n:
        s0 = max(0.0, w[i][0] - PAD); j = i
        while j + 1 < n and w[j + 1][1] + PAD - s0 <= MAXSEG: j += 1
        if j + 1 < n:   # need a cut: choose the best pause among words whose end lies in [s0 + 0.4*MAXSEG, j]
            best, bk = -1e9, j
            for k in range(i, j + 1):
                if w[k][1] - s0 < 0.4 * MAXSEG: continue
                g = w[k + 1][0] - w[k][1]; mid = (w[k + 1][0] + w[k][1]) / 2
                sc = g + (0.3 if not in_vad(mid, vad) else 0.0)
                if sc > best: best, bk = sc, k
            j = bk
        e0 = min(dur, w[j][1] + PAD if j + 1 == n else min(w[j][1] + PAD, (w[j][1] + w[j + 1][0]) / 2 + 0.01))
        segs.append((s0, e0, i, j)); i = j + 1
    out = []
    for k, (a, b, i, j) in enumerate(segs):
        if b - a < MINSEG and out:   # glue a tiny tail to the previous segment when it still fits
            pa, pb, pi, pj = out[-1]
            if b - pa <= MAXSEG: out[-1] = (pa, b, pi, j); continue
        out.append((a, b, i, j))
    return [(a, b, " ".join(words[i:j + 1])) for a, b, i, j in out], None

FILLER = {"हाँ", "हां", "हम्म", "अच्छा", "ok", "okay", "hmm", "haan", "ಹಾ", "ಹೂಂ", "ಸರಿ", "ಓಕೆ", "అవును", "సరే", "ఓకే", "ఆ", "yes", "no", "ji", "जी"}
def is_filler(t):
    w = re.sub(r"[^\w\s]", " ", t.lower()).split()
    return 0 < len(w) <= 2 and all(x in FILLER for x in w)

def empties(r, al):
    """Pauses with no aligned word: head, tail and inter-word gaps >= 1.5 s (0.25 s guard each side), 1-4 s long.
    Silero-silent ones rank first; ones with non-word Silero activity (clinic noise, babble) are allowed, as the
    point of these rows is to teach the model to emit nothing on noise."""
    w, vad, dur = al.get("words") or [], al.get("vad") or [], al["dur"]
    if not w: return []
    bounds = [(0.0, w[0][0])] + [(w[k][1], w[k + 1][0]) for k in range(len(w) - 1)] + [(w[-1][1], dur)]
    res = []
    for ga, gb in bounds:
        a, b = ga + 0.25, gb - 0.25
        if b - a < 1.0: continue
        b = min(b, a + 4.0); quiet = not any(not (vb <= a or va >= b) for va, vb in vad)
        res.append((a, b, quiet))
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--c3", required=True); ap.add_argument("--align", required=True)
    ap.add_argument("--heldout", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    held = {json.loads(l)["consult_uid"] for l in open(a.heldout)}
    AL = {}
    for p in sorted(glob.glob(a.align)):
        for l in open(p):
            x = json.loads(l); AL[x["id"]] = x
    st = collections.Counter(); hours = collections.defaultdict(lambda: collections.Counter())
    for split in ("main", "dev"):
        src = [json.loads(l) for l in open(f"{a.c3}/{split}.jsonl")]
        rows, cands = [], []
        for r in src:
            if r.get("uid") in held: st["drop_heldout"] += 1; continue
            L = r.get("lang")
            if L == "te" and (share(r["text"], KN) or 0) > 0.5: st["drop_te_kannada_script"] += 1; continue
            if r["dur"] <= MAXSEG:
                rows.append({**r, "text": numfmt.normalize(r["text"]), "recut": False}); st["keep_short"] += 1; continue
            al = AL.get(r["id"])
            if al is None or "words" not in al: st["drop_no_align"] += 1; hours[split]["dropped_h"] += r["dur"] / 3600; continue
            if al["score"] < MIN_SCORE: st["drop_low_score"] += 1; hours[split]["dropped_h"] += r["dur"] / 3600; continue
            segs, err = cut(r, al)
            if segs is None: st["drop_" + err] += 1; hours[split]["dropped_h"] += r["dur"] / 3600; continue
            for k, (s0, e0, txt) in enumerate(segs):
                parts = to_parts(r, al["map"], s0, e0)
                if not parts: continue
                rows.append({"id": f"{r['id']}~s{k:02d}", "uid": r.get("uid"), "patient_key": r.get("patient_key"), "lang": L,
                             "dur": round(sum(p["t1"] - p["t0"] for p in parts), 3), "text": numfmt.normalize(txt), "parts": parts,
                             "src": r.get("src"), "split": r.get("split"), "origin": r.get("origin"), "recut": True, "parent": r["id"]})
                st["recut_segments"] += 1
            st["recut_rows"] += 1
            for k, (s0, e0, quiet) in enumerate(empties(r, al)):
                parts = to_parts(r, al["map"], s0, e0)
                if parts: cands.append({"id": f"{r['id']}~e{k:02d}", "uid": r.get("uid"), "lang": L, "dur": round(e0 - s0, 3), "text": "",
                                        "parts": parts, "src": "empty", "quiet": quiet, "split": r.get("split"), "recut": True, "parent": r["id"]})
        n_fill = sum(is_filler(r["text"]) for r in rows); st[f"{split}_filler_rows"] = n_fill
        n_empty = max(0, int(EMPTY_FRAC / (1 - EMPTY_FRAC) * len(rows)) - n_fill)
        cands = [c for c in cands if c["dur"] >= 1.0]
        cands.sort(key=lambda x: (not x["quiet"], h01(x["id"]))); emp = cands[:n_empty]; st[f"{split}_empty_rows"] = len(emp); st[f"{split}_empty_cands"] = len(cands)
        rows += emp
        if split == "main":   # 1.5x te/kn: duplicate a deterministic half
            dup = [{**r, "id": r["id"] + "#w2", "dup_of": r["id"]} for r in rows if r.get("lang") in ("te", "kn") and r["text"] and h01(r["id"]) < 0.5]
            rows += dup; st["upweight_dup_rows"] = len(dup)
        rows.sort(key=lambda x: x["id"])
        with open(f"{a.out}/{split}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in rows:
            k = "empty" if not r["text"] else r.get("lang", "?")
            hours[split][k] += r["dur"] / 3600; hours[split]["rows_" + k] += 1
            if r["dur"] > MAXSEG + 0.01: st["over_max_after"] += 1
    for split in ("ext", "synth"):
        p = f"{a.c3}/{split}.jsonl"
        if os.path.exists(p):
            with open(f"{a.out}/{split}.jsonl", "w") as f:
                for l in open(p):
                    r = json.loads(l); r["text"] = numfmt.normalize(r["text"]); f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    hours[split][r.get("lang", "?")] += r["dur"] / 3600; hours[split]["rows"] += 1
    rep = {"stats": dict(st), "hours": {s: {k: round(v, 2) if "rows" not in k else int(v) for k, v in c.items()} for s, c in hours.items()},
           "params": {"MAXSEG": MAXSEG, "MIN_SCORE": MIN_SCORE, "EMPTY_FRAC": EMPTY_FRAC, "upweight": {"te": 1.5, "kn": 1.5}}}
    json.dump(rep, open(f"{a.out}/report.json", "w"), indent=1); print(json.dumps(rep, indent=1))

if __name__ == "__main__": main()
