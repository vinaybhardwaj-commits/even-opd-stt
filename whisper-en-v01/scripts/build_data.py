#!/usr/bin/env python3
"""Step 1 (t4, CPU): consult-English training windows for the Whisper large-v3-turbo fine-tune.
Teacher text = Saaras v4 English-tagged segments (reb tracks, saarasfill tx, saarasv4-pool clean tx). Clinical words corrected from
the Gemini-4 labels (complete consults only; en1 relabel > v3 > v2). Held-out consults and held-out patients are excluded and ASSERTED.
Writes data/cand_train.jsonl, data/cand_dev.jsonl, data/build_report.json, data/heldout_uids.txt, data/heldout_patients.txt."""
import sys, os, json, re, glob, hashlib, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wlib import *
from rapidfuzz import fuzz

DEV_PCT = 5
rep = collections.Counter()
held_u = heldout_uids()
held_p = heldout_patients()
assert len(held_u) == 600, len(held_u)
assert len(held_p) >= 594, len(held_p)
pm = patient_map()
print("heldout uids", len(held_u), "heldout patients", len(held_p), "patient map", len(pm), flush=True)

cands = {}
def offer(uid, path, src, mode, prio, created=""):
    c = cands.get(uid); k = (prio, created)
    if c is None or k > c["k"]:
        cands[uid] = {"path": path, "src": src, "mode": mode, "k": k}

for p in glob.glob(os.path.expanduser("~/eta-data/reb/*/*/_consults/*/tracks/stt.sarvam-saaras-v4__*.json")):
    uid = p.split("/_consults/")[1].split("/")[0]
    try:
        t = json.load(open(p))
    except Exception:
        continue
    if t.get("status") != "ok":
        continue
    ex = t.get("extras") or {}
    if isinstance(ex, dict) and ex.get("pool_set") == "unknown":
        rep["skip_pool_set_unknown_reb"] += 1; continue
    if sum(len((s.get("text") or "").split()) for s in t.get("segments", [])) < 1:
        continue
    mode = (ex.get("mode") if isinstance(ex, dict) else None) or (t.get("config") or {}).get("job_parameters", {}).get("mode") or "?"
    offer(uid, p, "reb", mode, 3 if mode == "transcribe" else 1, ex.get("created_at", "") if isinstance(ex, dict) else "")
fm = {r["consult_uid"]: r for r in tsv(FILL + "manifest.tsv")}
for u, r in fm.items():
    p = FILL + "tx/%s.json" % u
    if r["status"] == "ok" and os.path.exists(p):
        offer(u, p, "fill", r.get("mode", "?"), 2)
for r in tsv(POOL + "manifest.tsv"):
    u = r["consult_uid"]; p = POOL + "tx/%s.json" % u
    if r["status"] != "ok" or not os.path.exists(p):
        continue
    if r.get("set") != "clean":
        rep["skip_pool_not_clean"] += 1; continue
    try:
        t = json.load(open(p))
    except Exception:
        continue
    ex = t.get("extras") or {}
    if isinstance(ex, dict) and ex.get("pool_set") == "unknown":
        rep["skip_pool_set_unknown_track"] += 1; continue
    offer(u, p, "pool", r.get("mode", "?"), 2)
rep["consults_with_teacher"] = len(cands)

uni = {}
for u, c in cands.items():
    pk = pm.get(u)
    if u in held_u:
        rep["excl_heldout_uid"] += 1; continue
    if pk is None:
        rep["excl_patient_unknown"] += 1; continue
    if pk in held_p:
        rep["excl_heldout_patient"] += 1; continue
    uni[u] = dict(c, patient_key=pk)
assert not any(u in held_u or c["patient_key"] in held_p for u, c in uni.items()), "HELDOUT LEAK in universe"
rep["consults_after_exclusion"] = len(uni)
print("universe", len(uni), dict(rep), flush=True)

clips = {}
for r in jl(CLIPS + "index.jsonl"):
    clips[r["consult_uid"]] = r
def audio_loc(uid):
    r = clips.get(uid)
    if not r or r.get("status") != "cut":
        return None
    return {"ist_date": r["ist_date"], "room_slug": r["room_slug"],
            "local": CLIPS + "%s/%s/%s/consult.flac" % (r["ist_date"], r["room_slug"], uid),
            "r2": "consult-clips/%s/%s/%s/consult.flac" % (r["ist_date"], r["room_slug"], uid)}

def load_labels(path):
    d = collections.defaultdict(list)
    if not os.path.exists(path):
        return {}
    for r in jl(path):
        d[r["consult_uid"]].append(r)
    return {u: rs for u, rs in d.items() if all(x.get("complete") for x in rs) and not any(x.get("canary_hit") for x in rs)}
L_en = load_labels(LABEN + "labels.jsonl"); L3 = load_labels(LAB3 + "labels.jsonl"); L2 = load_labels(LAB2 + "labels.jsonl")
labels = {}; lab_src = {}
for nm, L in (("v2", L2), ("v3", L3), ("en1", L_en)):
    for u, rs in L.items():
        labels[u] = rs; lab_src[u] = nm
rep["labelled_complete_consults"] = len(labels); rep["labels_en1_consults"] = len(L_en)
print("labels complete consults", len(labels), "en1", len(L_en), flush=True)

def span_cands(tok, maxl=6):
    for L in range(1, maxl + 1):
        for i in range(0, len(tok) - L + 1):
            yield i, L, "".join(norm_tok(x) for x in tok[i:i + L])
def best_span(tok, key, lo=None, hi=None):
    best = (0, None, None)
    k = "".join(norm_tok(x) for x in key.split())
    if not k:
        return best
    nk = len(key.split())
    for i, L, s in span_cands(tok, min(6, nk + 2)):
        if L < max(1, nk - 1):
            continue
        if lo is not None and not (lo <= i <= hi):
            continue
        sc = fuzz.ratio(k, s)
        if sc > best[0]:
            best = (sc, i, L)
    return best

def correct_window(w, labs_pos):
    """Only POSITIVE labels falling in this window act. Conservative: a span is rewritten only when it is a near-phonetic
    misspelling of the term (ratio 72-88, no growth); a heard form already in the text is kept (generic or descriptive speech is
    not turned into a brand). The window is dropped when the term was spoken (label inside the window) but neither the term nor
    the heard form is anywhere in the text."""
    tok = []; sid = []
    for j, sg in enumerate(w["segs"]):
        ws_ = sg["text"].split(); tok += ws_; sid += [j] * len(ws_)
    applied = []; drop = False
    for r in labs_pos:
        t = r["t_sec"]
        strict = (w["t0"] - 0.5 <= t <= w["t1"] + 0.5)
        if not (w["t0"] - 6 <= t <= w["t1"] + 6):
            continue
        typ = r["type"]; cs = []
        for s in (r.get("target_text"), r.get("term")):
            c = clean_term(s)
            if typ == "drug":
                c = strip_dose(c)
            if c and len(c) >= 4 and c.lower() not in [x.lower() for x in cs] and len(c.split()) <= 5:
                cs.append(c)
        ha = clean_term(r.get("heard_as") or "")
        if ha and (len(ha.split()) > 6 or len(ha) < 3):
            ha = ""
        if not cs:
            continue
        frac = min(1.0, max(0.0, (t - w["t0"]) / max(1e-3, w["dur"])))
        centre = frac * len(tok); lo, hi = max(0, int(centre) - 14), int(centre) + 14
        sc_c = [(best_span(tok, c, lo, hi), c) for c in cs]
        (bs, bi, bl), bc = max(sc_c, key=lambda x: x[0][0])
        if bs >= 88:
            applied.append({"term": r["term"], "type": typ, "status": "already_correct", "key": bc}); continue
        if bl is not None and bl <= len(bc.split()) <= 2 and bs >= (75 if len(bc.split()) == 1 else 80):
            old = " ".join(tok[bi:bi + bl])
            tok[bi:bi + bl] = [bc]; sid[bi:bi + bl] = [sid[bi]]
            applied.append({"term": r["term"], "type": typ, "status": "replaced_term_span", "key": bc, "from": old, "to": bc, "score": round(bs, 1)}); continue
        if ha:
            hs, hi_, hl = best_span(tok, ha, lo, hi)
            if hs >= 85:
                seg_s = " ".join(tok[hi_:hi_ + hl])
                if typ == "drug" and fuzz.ratio(norm_tok(seg_s), norm_tok(bc)) >= 65:
                    tok[hi_:hi_ + hl] = [bc]; sid[hi_:hi_ + hl] = [sid[hi_]]
                    applied.append({"term": r["term"], "type": typ, "status": "replaced_heard_with_canonical", "key": bc, "from": seg_s, "to": bc})
                else:
                    applied.append({"term": r["term"], "type": typ, "status": "heard_in_text_kept", "key": seg_s, "heard": seg_s})
                continue
        applied.append({"term": r["term"], "type": typ, "status": "unresolved", "strict": strict})
        if strict:
            drop = True
    return tok, sid, applied, ("drop_unresolved" if drop else "ok")

def dev_of(pk):
    return int(hashlib.md5((pk + "|whisperft-v01").encode()).hexdigest(), 16) % 100 < DEV_PCT

out_train, out_dev = [], []
hrs = collections.Counter()
for n, (uid, c) in enumerate(sorted(uni.items())):
    try:
        segs = load_track(c["path"])
    except Exception:
        rep["track_load_fail"] += 1; continue
    tot = sum(s["t1"] - s["t0"] for s in segs)
    en = sum(s["t1"] - s["t0"] for s in segs if is_en_seg(s))
    if en <= 0:
        continue
    enfrac = en / max(tot, 1e-6)
    loc = audio_loc(uid)
    if loc is None:
        rep["no_audio_clip_consults"] += 1; continue
    ws = build_windows(segs)
    rep["windows_raw"] += len(ws)
    posl = [r for r in labels.get(uid, []) if r["train_use"] == "positive" and r.get("t_sec") is not None and not r.get("time_conflict")]
    for k, w in enumerate(ws):
        if w["tainted"]:
            rep["drop_tainted"] += 1; continue
        if w["dur"] < 1.0:
            rep["drop_short"] += 1; continue
        if w["nwords"] < 3:
            rep["drop_lt3words"] += 1; continue
        rate = w["nwords"] / w["dur"]
        if rate < 0.4 or rate > 6.5:
            rep["drop_rate"] += 1; continue
        tok, sid, applied, st = correct_window(w, posl)
        if st != "ok":
            rep["drop_unresolved_label"] += 1; continue
        cut0 = max(0.0, w["t0"] - PAD); cut1 = w["t1"] + PAD
        rs = rel_segments(w, cut0)
        for j in range(len(rs)):
            rs[j]["text"] = " ".join(t_ for t_, s_ in zip(tok, sid) if s_ == j)
        rs = [r_ for r_ in rs if r_["text"]]
        pk = c["patient_key"]
        rec = {"id": "%s_%03d" % (uid, k), "uid": uid, "patient_key": pk, "split": "dev" if dev_of(pk) else "train",
               "t0": round(cut0, 2), "t1": round(cut1, 2), "dur": round(cut1 - cut0, 2), "text": " ".join(tok), "segs": rs,
               "teacher_text": w["text"], "labs": applied, "n_labs": len(applied), "src": c["src"], "mode": c["mode"],
               "en_frac": round(enfrac, 3), "lab_src": lab_src.get(uid), "audio": loc}
        assert uid not in held_u and pk not in held_p
        (out_dev if rec["split"] == "dev" else out_train).append(rec)
        hrs[rec["split"]] += rec["dur"] / 3600
        rep["win_" + rec["split"]] += 1
        for a in applied:
            rep["lab_" + a["status"]] += 1
    if n % 200 == 0:
        print("..", n, len(out_train), len(out_dev), flush=True)

for r in out_train + out_dev:
    assert r["uid"] not in held_u and r["patient_key"] not in held_p
tr_p = {r["patient_key"] for r in out_train}; dv_p = {r["patient_key"] for r in out_dev}
assert not (tr_p & dv_p), "patient in both train and dev"
os.makedirs(H + "data", exist_ok=True)
with open(H + "data/cand_train.jsonl", "w") as f:
    for r in out_train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(H + "data/cand_dev.jsonl", "w") as f:
    for r in out_dev: f.write(json.dumps(r, ensure_ascii=False) + "\n")
open(H + "data/heldout_uids.txt", "w").write("\n".join(sorted(held_u)) + "\n")
open(H + "data/heldout_patients.txt", "w").write("\n".join(sorted(held_p)) + "\n")
byc = collections.defaultdict(float)
for r in out_train + out_dev:
    byc[(r["src"], "english_dominant" if r["en_frac"] >= 0.85 else "mixed")] += r["dur"] / 3600
rep2 = dict(rep)
rep2.update({"train_windows": len(out_train), "dev_windows": len(out_dev), "train_hours": round(hrs["train"], 3), "dev_hours": round(hrs["dev"], 3),
             "train_consults": len({r["uid"] for r in out_train}), "dev_consults": len({r["uid"] for r in out_dev}),
             "train_patients": len(tr_p), "dev_patients": len(dv_p), "hours_by_src_class": {"%s/%s" % k: round(v, 2) for k, v in byc.items()},
             "heldout_assert": "passed: %d held-out uids, %d held-out patients, none in %d train + %d dev windows" % (len(held_u), len(held_p), len(out_train), len(out_dev))})
json.dump(rep2, open(H + "data/build_report.json", "w"), indent=1)
print(json.dumps(rep2, indent=1))
print("BUILD_DATA_DONE")
