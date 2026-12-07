#!/usr/bin/env python3
"""Build the v0.5 training manifests (CPU, t4). One UNION over every source, cleaned once, so no source can leak around another.
Sources (each optional; missing = skipped and reported), all rows keep schema {id,uid,patient_key,lang,dur,text,parts[{path,t0,t1,(ref)}],src,split}:
  main    unified-v04 train.jsonl; rxfix rows (rxfix/out/train_rxfix.jsonl, split=train only) REPLACE same-id rows and new ids are appended (also fine if the file is the full set)
  recover recover/out/{train_recovered,train_recovered_en}.jsonl (train) and dev_recovered.jsonl (dev candidates)
  pool    v05-pool-20261206/out/pool_train.jsonl (label-scale pool)
  synth   synth/out/synth_v1.jsonl, tagged src=synth + synthetic=true, kept in its own file so the trainer mixes it at --synth_frac
Rules (eval config = default; --prod relaxes the held-out ones):
  1. patient-clean: no row whose patient is a held-out or fresh-v0.6 patient; null patient_key is resolved from every uid->patient we know, else dropped (--null_patient keep keeps them, UNSAFE)
  2. consult-clean: no row whose uid is a held-out or fresh consult
  3. room+time-clean (data-refute F1/F4/F5): no row whose absolute interval overlaps a held-out consult, a fresh v0.6 consult (when reb has its interval) or a final dev consult (roomtime.py)
  4. dev is patient-clean over the whole union (dev patients not in any train source); if < --min_dev_pat dev patients remain, whole train patients move to dev
  5. NO consent filtering (V ruling 17:00, RULINGS.md): the held-out set is the only exclusion.
usage: build_manifests.py --out DIR [--sample 0.01] [--seed 5] [--prod] [--null_patient drop|keep]
writes DIR/{main,synth,dev}.jsonl (+pool.jsonl when present) and DIR/report.json (counts only). main = v04+rxfix+recover+pool union (the trainer treats it as one stream); pool.jsonl is only written when --split_pool is given."""
import json, os, sys, random, argparse, collections, csv, re, unicodedata, bisect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import roomtime
F = os.path.expanduser("~/oc/fable/"); V05 = F + "v05-20261206/"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--sample", type=float, default=1.0); ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--min_dev_pat", type=int, default=60); ap.add_argument("--null_patient", default="drop", choices=["drop", "keep"]); ap.add_argument("--split_pool", action="store_true")
ap.add_argument("--prod", action="store_true", help="v05-prod (V ruling 17:05): held-out consults are allowed in training (only fresh v0.6 stays protected) and the held-out windows with teacher text and Gemini-confirmed term labels are ADDED")
ap.add_argument("--allow_missing_audio", action="store_true", help="keep rows whose audio is not on t4 (path None = R2 only, or file absent)"); ap.add_argument("--with_synth", "--with-synth", action="store_true", help="add ../synth/out/synth_v1.jsonl if it exists AND passes the schema check (parts+dur+text, terms as text); default: no synth rows")
ap.add_argument("--retx_limit", type=int, default=0, help="test: apply only the first N patch rows"); ap.add_argument("--synth_langs", default="kn,hi,te,en"); ap.add_argument("--retx_patch", default=V05 + "rxfix/work/retx/full/patch.jsonl"); ap.add_argument("--main"); ap.add_argument("--synth"); ap.add_argument("--pool"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); R = random.Random(a.seed); rep = {"sample": a.sample, "config": "prod" if a.prod else "eval", "null_patient": a.null_patient}
def tsv(p): return list(csv.DictReader(open(p), delimiter="\t")) if os.path.exists(p) else []
def load(p): return [json.loads(l) for l in open(p) if l.strip()] if p and os.path.exists(p) else None
HO_T = tsv(F + "nextevent-v2-20261205/heldout600.tsv"); FR_T = tsv(F + "v05-pool-20261206/fresh_heldout_v06.tsv")
HOU = {r["consult_uid"] for r in HO_T}; HOP = {l.strip() for l in open(F + "nextevent-v2-20261205/heldout_patients600.txt") if l.strip()}
FRU = {r["consult_uid"] for r in FR_T}; FRP = {r["patient_key"] for r in FR_T if r.get("patient_key")}
PROT_U = FRU | (set() if a.prod else HOU); PROT_P = FRP | (set() if a.prod else HOP)   # protected consults / patients for TRAINING in this config
# ---- sources
sources = {}
mp = a.main or F + "unified-v04-20261206/data/train.jsonl"; main = load(mp); assert main, "no v04 train manifest"
for r in main: r.setdefault("origin", "v04")
rx = load(V05 + "rxfix/out/train_rxfix.jsonl"); rep["rxfix_present"] = rx is not None
if rx is not None:
    rx = [r for r in rx if r.get("split", "train") == "train"]; byid = {r["id"]: r for r in rx}; rep["rxfix_rows"] = len(rx)
    main = [dict(byid.pop(r["id"], r), origin="rxfix") if r["id"] in byid else r for r in main]; main += [dict(r, origin="rxfix") for r in byid.values()]; rep["rxfix_new_ids"] = len(byid)
rec = []
for fn in ("train_recovered.jsonl", "train_recovered_en.jsonl"):
    x = load(V05 + "recover/out/" + fn)
    if x is not None: rec += [dict(r, origin="recover") for r in x]
rep["recover_train_rows_in"] = len(rec)
_pp = a.retx_patch; _done = os.path.join(os.path.dirname(_pp), "RETX_DONE"); _done = _done if os.path.exists(_done) else os.path.join(os.path.dirname(_pp), "apply_stats.json"); rep["retx_patch_present"] = os.path.exists(_pp); rep["retx_done_marker"] = os.path.exists(_done)
if os.path.exists(_pp) and os.path.exists(_done):   # apply only merged rows (patch.jsonl holds merged rows only); terms with t-spans
    P_ = {}
    for l in open(_pp):
        o = json.loads(l); P_[o["id"]] = o
        if a.retx_limit and len(P_) >= a.retx_limit: break
    n_p = 0
    for rows in (main, rec):
        for r in rows:
            o = P_.get(r["id"])
            if o: r["text_orig"] = r["text"]; r["text"] = o["text"]; r["terms"] = sorted({t["term"] for t in o.get("terms", [])}); r["term_spans"] = o.get("terms"); r["retx"] = o.get("src", "retx"); n_p += 1
    rep["retx_rows_patched"] = n_p; rep["retx_patch_rows"] = len(P_)
pool = load(a.pool or F + "v05-pool-20261206/out/pool_train.jsonl"); pool = [dict(r, origin="pool") for r in pool] if pool else None; rep["pool_present"] = pool is not None
pool_dev = []
if pool is not None:   # round B: pool rows tagged split=dev go to dev ONLY; ta rows dropped (no ta in training langs)
    rep["pool_rows_in"] = len(pool); rep["pool_ta_dropped"] = sum(r.get("lang") == "ta" for r in pool)
    pool = [r for r in pool if r.get("lang") != "ta"]; pool_dev = [dict(r, origin="pool_dev") for r in pool if r.get("split") == "dev"]; pool = [r for r in pool if r.get("split") != "dev"]
    _po = json.load(open(V05 + "recipe/state/pool_offsets.json")) if os.path.exists(V05 + "recipe/state/pool_offsets.json") else {}
    rep["pool_no_offset_dropped"] = sum(r["id"] not in _po for r in pool + pool_dev)   # offsets re-derived by scripts/pool_offsets.py (round B2); rows without one cannot be room+time/dedupe checked
    pool = [r for r in pool if r["id"] in _po]; pool_dev = [r for r in pool_dev if r["id"] in _po]
    rep["pool_train_rows"] = len(pool); rep["pool_dev_rows"] = len(pool_dev)
synth = load(a.synth or V05 + "synth/out/synth_v1.jsonl") if a.with_synth else None; rep["synth_requested"] = a.with_synth
def synth_schema_ok(rows):
    bad = collections.Counter()
    for r in rows[:5000]:
        if not r.get("id"): bad["no_id"] += 1
        if not r.get("parts") or not all(p.get("path") for p in r["parts"]): bad["no_parts"] += 1
        if not isinstance(r.get("dur"), (int, float)): bad["no_dur"] += 1
        if not r.get("text", "").strip(): bad["no_text"] += 1
        if any(not isinstance(t, str) or re.fullmatch(r"m\d+", t) for t in r.get("terms", [])): bad["terms_not_text"] += 1
    return bad
if synth is not None:
    sb = synth_schema_ok(synth); rep["synth_schema_bad"] = dict(sb)
    if sb: print("SYNTH SCHEMA CHECK FAILED, synth not added:", dict(sb)); synth = None
if synth is not None:
    _l = set(a.synth_langs.split(",")); _n = len(synth); synth = [r for r in synth if r.get("lang") in _l]; rep["synth_rows_all_langs"] = _n; rep["synth_rows_langs_kept"] = len(synth)
rep["synth_present"] = synth is not None
if synth is not None:
    for r in synth:
        r["src"] = "synth"; r["synthetic"] = True; r["origin"] = "synth"; r["lang"] = r.get("lang", "en")
        for p in r.get("parts", []):
            if p["path"].startswith("/synth/"): p["path"] = "/vol" + p["path"]   # Volume root /synth/v1/ = /vol/synth/v1/
dev = load(F + "unified-v04-20261206/data/dev.jsonl"); dev = [dict(r, origin="v04dev") for r in dev]
dr = load(V05 + "recover/out/dev_recovered.jsonl"); dev += [dict(r, origin="recover_dev") for r in (dr or [])]; dev += pool_dev
# ---- normalise every row like main (v0.4 build_data.norm: NFC, punctuation/symbols to space, keep case) and fix script-vs-lang tags
def norm(t):
    t = unicodedata.normalize("NFC", t); t = "".join(" " if unicodedata.category(c)[0] in "PSC" and c != "'" else c for c in t); return re.sub(r"\s+", " ", t).strip()
SC = {"KANNADA": "kn", "DEVANAGARI": "hi", "TELUGU": "te", "LATIN": "en"}
def script_share(t):
    c = collections.Counter(unicodedata.name(ch, "? ").split()[0] for ch in t if unicodedata.category(ch)[0] == "L"); n = sum(c.values())
    return (c.most_common(1)[0][0], c.most_common(1)[0][1] / n) if n else (None, 0.0)
def normalise(rows, name):
    out = []; c = collections.Counter()
    for r in rows:
        t = norm(r.get("text", ""))
        if t != r.get("text"): c["text_changed"] += 1
        r["text"] = t
        if not t: c["dropped_empty"] += 1; continue
        d, sh = script_share(t); exp = {"kn": "KANNADA", "hi": "DEVANAGARI", "te": "TELUGU", "en": "LATIN"}.get(r.get("lang"))
        if d and d != exp and d != "LATIN":   # non-Latin dominant script that is not the tagged language's script
            if d in SC and sh >= 0.8: r["lang_orig"] = r.get("lang"); r["lang"] = SC[d]; c["retagged"] += 1
            else: c["dropped_script_ambiguous"] += 1; continue
        elif r.get("lang") == "en" and d and d != "LATIN": c["dropped_script_ambiguous"] += 1; continue
        out.append(r)
    for k, v in c.items(): rep["%s_norm_%s" % (name, k)] = v
    return out
BAD = {json.loads(l)["id"] for l in open(V05 + "recover/out/d_gate_tags.jsonl") if '"bad_label_likely"' in l} if os.path.exists(V05 + "recover/out/d_gate_tags.jsonl") else set()
def drop_bad_label(rows, name):
    keep = [r for r in rows if not (r.get("src") == "v02" and r["id"].split("+")[0] in BAD)]; rep[name + "_dropped_bad_label_likely"] = len(rows) - len(keep); return keep
main = normalise(drop_bad_label(main, "main"), "main"); rec = normalise(rec, "recover"); dev = normalise(dev, "dev")
_T0 = sum(bool(r.get("terms")) for r in (pool or []))
if pool is not None: pool = normalise(pool, "pool")
if synth is not None: synth = normalise(synth, "synth")
# ---- patient resolution: every uid->patient we know (rows of any source, held-out and fresh tables, pool keys)
u2p = {}
for r in HO_T + FR_T:
    if r.get("patient_key"): u2p[r["consult_uid"]] = r["patient_key"]
for rows in (main, rec, pool or [], dev):
    for r in rows:
        if r.get("patient_key") and r.get("uid"): u2p.setdefault(r["uid"], r["patient_key"])
pk = load(None); pkf = F + "v05-pool-20261206/data/pool_keys.json"
if os.path.exists(pkf):
    for u, d in json.load(open(pkf)).items():
        if d.get("keys") and len(d["keys"]) == 1: u2p.setdefault(u, d["keys"][0])
def resolve(rows, name):
    n_null = n_res = 0
    for r in rows:
        if not r.get("patient_key"):
            n_null += 1; p = u2p.get(r.get("uid"))
            if p: r["patient_key"] = p; n_res += 1
    rep[name + "_null_patient"] = n_null; rep[name + "_null_patient_resolved"] = n_res
# ---- cleaning
LK = roomtime.Leak(PROT_U); rep["roomtime_protected_consults"] = LK.protected; rep["roomtime_protected_with_interval"] = LK.protected_with_iv
def clean(rows, name, dev_like=False):
    resolve(rows, name); c = collections.Counter(); out = []
    for r in rows:
        if not r.get("patient_key"):
            if a.null_patient == "drop": c["null_patient_dropped"] += 1; continue
            r["patient_key"] = "uid:" + str(r.get("uid"))
        if r["patient_key"] in PROT_P: c["protected_patient"] += 1; continue
        if r.get("uid") in PROT_U: c["protected_consult"] += 1; continue
        LK.unchecked = 0
        if LK.hit(r): c["roomtime"] += 1; continue
        c["unchecked_no_interval"] += LK.unchecked; out.append(r)
    for k, v in c.items(): rep["%s_dropped_%s" % (name, k) if not k.startswith("unchecked") else "%s_%s" % (name, k)] = v
    return out
main = clean(main, "main"); rec = clean(rec, "recover"); pool = clean(pool, "pool") if pool is not None else None; dev = clean(dev, "dev")
rep["pool_terms_rows_after_normalise"] = _T0 if "_T0" in globals() else None; rep["pool_terms_rows_after_clean"] = sum(bool(r.get("terms")) for r in (pool or []))
if synth is not None: rep["synth_rows_in"] = len(synth)
def audio_ok(r): return all(p.get("path") and (os.path.exists(p["path"]) or p["path"].startswith("/vol/")) for p in r.get("parts", []))
if not a.allow_missing_audio:   # rows whose audio is R2-only (path None) or absent on t4 cannot be uploaded from here: dropped and counted; fetch them to the Volume, then rebuild with them
    for nm in ("main", "rec", "pool"):
        rows = {"main": main, "rec": rec, "pool": pool}[nm]
        if rows is None: continue
        keep = [r for r in rows if audio_ok(r)]; rep[nm + "_dropped_audio_not_on_t4"] = len(rows) - len(keep)
        if nm == "main": main = keep
        elif nm == "rec": rec = keep
        else: pool = keep
    dev = [r for r in dev if audio_ok(r)]
# slice sanity (round-A crash): a consult-ref slice whose t1 is past the end of the flac on t4 is unreadable (LibsndfileError at seek). Drop such rows, and every row of a consult that has one (its offsets cannot be trusted).
try: import soundfile as _sf
except Exception: _sf = None
_dur = {}
def _fdur(p):
    if p not in _dur:
        try: i = _sf.info(p); _dur[p] = i.frames / i.samplerate
        except Exception: _dur[p] = -1.0
    return _dur[p]
def slice_bad(r): return any(p.get("ref") in ("consult", "slice") and p.get("path") and (_fdur(p["path"]) < 0 or p["t1"] > _fdur(p["path"]) + 0.05) for p in r.get("parts", []))
if _sf is not None:
    for nm in ("main", "rec", "pool", "dev"):
        rows = {"main": main, "rec": rec, "pool": pool, "dev": dev}[nm]
        if rows is None: continue
        badu = {r["uid"] for r in rows if slice_bad(r)}; keep = [r for r in rows if r["uid"] not in badu]; rep[nm + "_dropped_unreadable_slice_rows"] = len(rows) - len(keep); rep[nm + "_unreadable_slice_consults"] = len(badu)
        if nm == "main": main = keep
        elif nm == "rec": rec = keep
        elif nm == "pool": pool = keep
        else: dev = keep
# known-bad consults (round A: recover flacs cut from truncated consult audio fail at seek): state/exclude_uids.txt
XU = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "state", "exclude_uids.txt")).read().split()) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "state", "exclude_uids.txt")) else set()
for nm in ("main", "rec", "pool", "dev"):
    rows = {"main": main, "rec": rec, "pool": pool, "dev": dev}[nm]
    if rows is None or not XU: continue
    keep = [r for r in rows if r.get("uid") not in XU]; rep[nm + "_dropped_exclude_uids"] = len(rows) - len(keep)
    if nm == "main": main = keep
    elif nm == "rec": rec = keep
    elif nm == "pool": pool = keep
    else: dev = keep
# dedupe ids across sources (first wins: main, recover, pool)
seen = set(); union = []
for rows in (main, rec, pool or []):
    for r in rows:
        if r["id"] in seen: rep["dup_ids_dropped"] = rep.get("dup_ids_dropped", 0) + 1; continue
        seen.add(r["id"]); union.append(r)
# duplicate audio: drop rows >50% inside a KEPT row of the same room (longest rows kept first); keep one copy
def dedupe_audio(rows):
    W = [(roomtime.wall(LK, r), r) for r in rows]; order = sorted(range(len(W)), key=lambda i: (-bool(rows[i].get("terms")), -rows[i].get("dur", 0), rows[i]["id"])); kept = collections.defaultdict(list); drop = set(); starts = {}   # rows with clinical terms are kept first, then longest
    for i in order:
        w = W[i][0]
        if not w: continue
        L = kept[w[0]]; ss = starts.setdefault(w[0], []); k = bisect.bisect_left(ss, w[1] - 120000); best = 0
        while k < len(L) and L[k][0] < w[2]:
            best = max(best, (min(w[2], L[k][1]) - max(w[1], L[k][0])) / max(1, w[2] - w[1])); k += 1
        if best > 0.5: drop.add(i); continue
        pos = bisect.bisect(ss, w[1]); ss.insert(pos, w[1]); L.insert(pos, (w[1], w[2]))
    return [r for i, r in enumerate(rows) if i not in drop], len(drop)
rep["pool_terms_rows_before_dedupe"] = sum(bool(r.get("terms")) and r.get("origin") == "pool" for r in union); union, nd = dedupe_audio(union); rep["main_dropped_duplicate_audio"] = nd; rep["pool_terms_rows_after_dedupe"] = sum(bool(r.get("terms")) and r.get("origin") == "pool" for r in union)
# ---- dev: patient-clean over the union, then train rows must not room+time-overlap the final dev consults
tp = collections.defaultdict(list)
for r in union: tp[r["patient_key"]].append(r)
dev_pat = {r["patient_key"] for r in dev}; rep["dev_rows_in"] = len(dev); rep["dev_patients_in"] = len(dev_pat); rep["dev_patients_overlapping_train"] = len(dev_pat & set(tp))
dev = [r for r in dev if r["patient_key"] not in tp]; left = {r["patient_key"] for r in dev}
if len(left) < a.min_dev_pat:
    cand = sorted((p for p in tp if p not in left), key=lambda p: (p not in dev_pat, len(tp[p]))); moved = 0
    for p in cand:
        if len(left) >= a.min_dev_pat: break
        dev += [dict(r, split="dev") for r in tp.pop(p)]; left.add(p); moved += 1
    union = [r for r in union if r["patient_key"] in tp]; rep["patients_moved_train_to_dev"] = moved
LKD = roomtime.Leak({r["uid"] for r in dev}); n0 = len(union); LKD.unchecked = 0
union = [r for r in union if not LKD.hit(r)]; rep["train_dropped_roomtime_vs_dev"] = n0 - len(union)
def inside_union(rows, other):   # rows >50% inside some row of `other` (same room, real offsets)
    I = collections.defaultdict(list)
    for r in other:
        w = roomtime.wall(LK, r)
        if w: I[w[0]].append((w[1], w[2]))
    for k in I: I[k].sort()
    bad = set()
    for j, r in enumerate(rows):
        w = roomtime.wall(LK, r)
        if not w: continue
        L = I.get(w[0], []); k = bisect.bisect_left([x[0] for x in L], w[1] - 120000)
        while k < len(L) and L[k][0] < w[2]:
            if (min(w[2], L[k][1]) - max(w[1], L[k][0])) / max(1, w[2] - w[1]) > 0.5: bad.add(j); break
            k += 1
    return bad
_b = inside_union(dev, union); dev = [r for j, r in enumerate(dev) if j not in _b]; rep["dev_dropped_duplicate_audio_of_train"] = len(_b)
_b2 = inside_union(union, dev); union = [r for j, r in enumerate(union) if j not in _b2]; rep["train_dropped_duplicate_audio_of_dev"] = len(_b2)
rep["dev_rows"] = len(dev); rep["dev_patients"] = len({r["patient_key"] for r in dev})
trp = {r["patient_key"] for r in union}; assert not ({r["patient_key"] for r in dev} & trp), "dev/train patient overlap"
assert not (trp & PROT_P) and not ({r["patient_key"] for r in dev} & PROT_P) and not ({r.get("uid") for r in union} & PROT_U), "protected leak"
# ---- prod: add the held-out windows (teacher text = Saaras v4) with Gemini-confirmed terms; the resulting model is never scored on the old held-out
if a.prod:
    HW = [json.loads(l) for l in open(F + "whisperft-20261206/data/heldout_eval.jsonl") if l.strip()]; lab = collections.defaultdict(list)
    for l in open(F + "heldout-labels-20261205/merged_labels.jsonl"):
        r = json.loads(l)
        if r.get("train_use") == "positive" and r.get("complete") not in (False, "False") and r.get("canary_hit") in (False, "False", None) and r.get("t_sec") not in (None, "None"): lab[r["consult_uid"]].append((float(r["t_sec"]), r["term"]))
    n_t = 0
    for w in HW:
        terms = sorted({t for ts, t in lab.get(w["uid"], []) if w["t0"] - 1 <= ts <= w["t1"] + 1}); n_t += bool(terms)
        union.append({"id": w["id"], "uid": w["uid"], "patient_key": w["patient_key"], "lang": "en", "dur": w["dur"], "text": norm(w["text"]), "terms": terms, "src": "heldout_teacher", "origin": "heldout_teacher", "split": "train",
                      "parts": [{"path": F.rstrip("/") + "/whisperft-20261206/data/audio_ho/%s/%s.wav" % (w["uid"], w["id"]), "t0": 0.0, "t1": w["dur"]}]})
    _ids = collections.Counter(r["id"] for r in union); assert max(_ids.values()) == 1, "prod heldout id collision"
    rep["prod_heldout_windows_added"] = len(HW); rep["prod_heldout_windows_with_terms"] = n_t
# ---- write
def samp(rows): return R.sample(rows, max(1, int(len(rows) * a.sample))) if a.sample < 1 and rows else rows
outs = [("main", union), ("dev", dev)] + ([("synth", synth)] if synth is not None else [])
for name, rows in outs:
    if rows is None: continue
    rows = samp(rows) if not (name == "dev" and a.sample < 1 and len(rows) < 300) else rows
    with open("%s/%s.jsonl" % (a.out, name), "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep[name + "_rows"] = len(rows); rep[name + "_hours"] = round(sum(r.get("dur", 0) for r in rows) / 3600, 2); rep[name + "_lang"] = dict(collections.Counter(r.get("lang") for r in rows)); rep[name + "_origin"] = dict(collections.Counter(r.get("origin") for r in rows))
files = collections.Counter()
for name, rows in outs:
    for r in rows or []:
        for p in r.get("parts", []): files[p["path"]] += 1
open(a.out + "/audio_files.txt", "w").write("\n".join(sorted(files)) + "\n"); rep["unique_audio_files"] = len(files)
for name, rows in outs:
    if rows is None: continue
    hs = collections.defaultdict(float); ts = collections.Counter()
    for r in rows:
        hs["%s|%s" % ((r.get("src") or "?").split("_")[0], r.get("lang"))] += r.get("dur", 0) / 3600
        if r.get("terms"): ts[(r.get("src") or "?").split("_")[0]] += 1
    rep[name + "_hours_by_src_lang"] = {k: round(v, 2) for k, v in sorted(hs.items())}; rep[name + "_rows_with_terms"] = sum(ts.values()); rep[name + "_rows_with_terms_by_src"] = dict(ts)
json.dump(rep, open(a.out + "/report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
