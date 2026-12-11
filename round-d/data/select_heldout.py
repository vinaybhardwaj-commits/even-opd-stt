"""Pick the Round D frozen held-out eval set: 60 x 3-min clips from December prod-scribe consults (2026-12-03 onward,
after the last training consult 2026-12-02), never in any training manifest. Stratified by language (dominant language of
the clip per Saaras v4 entries), doctor (<= MAXDOC clips each) and room (<= MAXROOM each); Telugu gets >= 20 min.
Reads the prod-scribe mirror's transcript.json (read-only). Writes a selection jsonl (ids, times, strata; no text).
usage: select_heldout.py ROOT EXCLUDE_UIDS.txt OUT.jsonl"""
import json, glob, collections, random, sys, os
ROOT, EXCL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
QUOTA = {"en": 20, "kn": 16, "hi": 14, "te": 10}
CLIP, MAXDOC, MAXROOM = 180.0, 3, 6
excl = {l.strip() for l in open(EXCL) if l.strip()} if os.path.exists(EXCL) else set()
rng = random.Random(20261211); cands = []
for f in sorted(glob.glob(ROOT + "/*/*/*.transcript.json")):
    d = json.load(open(f))
    if (d.get("consult_date") or "") < "2026-12-03" or d.get("consult_uid") in excl: continue
    E = [e for e in d.get("entries") or [] if e.get("end_s") is not None and e.get("start_s") is not None]
    if not E or (d.get("duration_s") or 0) < CLIP + 30: continue
    audio = [p for p in glob.glob(os.path.dirname(f) + "/" + os.path.basename(f).split(".")[0] + "*") if p.endswith((".webm", ".m4a", ".wav", ".flac", ".ogg"))]
    if not audio: continue
    wins = []
    for s0 in range(15, int(d["duration_s"] - CLIP), 15):
        lm = collections.Counter(); sp = 0.0
        for e in E:
            ov = max(0.0, min(e["end_s"], s0 + CLIP) - max(e["start_s"], s0))
            if ov: lm[(e.get("language_code") or "en")[:2]] += ov; sp += ov
        if sp:
            L, lv = lm.most_common(1)[0]
            if L in QUOTA: wins.append((L, sp, lv / sp, s0))
    te = [w for w in wins if w[0] == "te" and w[2] >= 0.5]   # Telugu is scarce: prefer a Telugu window when the consult has one
    pool = te or wins
    best = max(pool, key=lambda w: (w[1] * w[2], w[1])) if pool else None
    if best and best[1] >= 0.5 * CLIP:
        cands.append({"consult_uid": d["consult_uid"], "consult_date": d["consult_date"], "doctor_uid": d.get("doctor_uid"), "room_id": d.get("room_id"),
                      "lang": best[0], "lang_share": round(best[2], 2), "speech_s": round(best[1], 1), "t0": best[3], "t1": best[3] + CLIP,
                      "audio": os.path.relpath(audio[0], ROOT), "transcript": os.path.relpath(f, ROOT), "duration_s": d["duration_s"]})
rng.shuffle(cands); cands.sort(key=lambda c: -c["lang_share"])
sel, nd, nr, nl = [], collections.Counter(), collections.Counter(), collections.Counter()
for strict in (True, False):
    for c in cands:
        if c in sel or nl[c["lang"]] >= QUOTA[c["lang"]]: continue
        if strict and (nd[c["doctor_uid"]] >= MAXDOC or nr[c["room_id"]] >= MAXROOM): continue
        sel.append(c); nd[c["doctor_uid"]] += 1; nr[c["room_id"]] += 1; nl[c["lang"]] += 1
with open(OUT, "w") as f:
    for i, c in enumerate(sorted(sel, key=lambda c: (c["lang"], c["consult_date"]))): f.write(json.dumps({"clip_id": "rdh-%02d" % i, **c}) + "\n")
print(json.dumps({"candidates": len(cands), "by_lang_cand": dict(collections.Counter(c["lang"] for c in cands)), "selected": len(sel), "by_lang": dict(nl),
                  "doctors": len(nd), "rooms": len(nr), "max_per_doctor": max(nd.values()), "te_min": round(nl["te"] * CLIP / 60)}))
