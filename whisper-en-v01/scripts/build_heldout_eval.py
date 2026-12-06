#!/usr/bin/env python3
"""Held-out English evaluation windows: Saaras v4 English-tagged windows of the 600 frozen held-out consults (reference text = Saaras v4 as is,
no label correction), plus the positive clinical labels (heldout-labels merged_labels.jsonl) that fall inside them. Writes data/heldout_eval.jsonl."""
import sys, os, json, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wlib import *
held = tsv(NV2 + "heldout600.tsv"); assert len(held) == 600
fm = {r["consult_uid"]: r for r in tsv(FILL + "manifest.tsv")}
clips = {r["consult_uid"]: r for r in jl(CLIPS + "index.jsonl")}
mini_ok = {r["consult_uid"] for r in tsv(NV1 + "mini_tx_manifest_v2.tsv") if r["status"] == "ok"}
rep = collections.Counter(); out = []
for r in held:
    u = r["consult_uid"]; p = r.get("saaras_path") or ""
    if not p or not os.path.exists(p):
        q = FILL + "tx/%s.json" % u
        p = q if (fm.get(u, {}).get("status") == "ok" and os.path.exists(q)) else ""
    if not p:
        rep["no_saaras"] += 1; continue
    c = clips.get(u)
    if not c or c.get("status") != "cut":
        rep["no_clip"] += 1; continue
    segs = load_track(p); rep["consults_with_saaras"] += 1
    loc = {"ist_date": c["ist_date"], "room_slug": c["room_slug"], "local": CLIPS + "%s/%s/%s/consult.flac" % (c["ist_date"], c["room_slug"], u),
           "r2": "consult-clips/%s/%s/%s/consult.flac" % (c["ist_date"], c["room_slug"], u)}
    n = 0
    for k, w in enumerate(build_windows(segs)):
        if w["tainted"] or w["dur"] < 1.0 or w["nwords"] < 3 or w["nwords"] / w["dur"] > 6.5 or w["nwords"] / w["dur"] < 0.4:
            continue
        cut0 = max(0.0, w["t0"] - PAD); cut1 = w["t1"] + PAD
        out.append({"id": "%s_%03d" % (u, k), "uid": u, "patient_key": r["patient_key"], "t0": round(cut0, 2), "t1": round(cut1, 2), "dur": round(cut1 - cut0, 2),
                    "s0": round(w["t0"], 2), "s1": round(w["t1"], 2), "text": w["text"], "audio": loc, "has_mini": u in mini_ok}); n += 1
    if n: rep["consults_with_english_windows"] += 1
    rep["windows"] += n
    if u in mini_ok and n: rep["english_consults_with_mini"] += 1
with open(H + "data/heldout_eval.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
rep["hours"] = round(sum(o["dur"] for o in out) / 3600, 2); rep["hours_with_mini"] = round(sum(o["dur"] for o in out if o["has_mini"]) / 3600, 2)
# positives inside English windows
wins = collections.defaultdict(list)
for o in out: wins[o["uid"]].append((o["s0"], o["s1"]))
npos = 0; pos = []
cons = collections.defaultdict(list)
for r in jl(HOLAB + "merged_labels.jsonl"): cons[r["consult_uid"]].append(r)
for u, rs in cons.items():
    if u not in wins or not all(x.get("complete") for x in rs) or any(x.get("canary_hit") for x in rs): continue
    for x in rs:
        if x["train_use"] == "positive" and x.get("t_sec") is not None:
            t = x["t_sec"]
            if any(a - 1.0 <= t <= b + 1.0 for a, b in wins[u]):
                pos.append({"uid": u, "term": x["term"], "type": x["type"], "t_sec": t, "target_text": x.get("target_text"), "heard_as": x.get("heard_as")}); npos += 1
json.dump(pos, open(H + "data/heldout_pos_in_english.json", "w"), ensure_ascii=False)
rep["positives_in_english_windows"] = npos
rep["held_uid_assert"] = all(o["uid"] in {r["consult_uid"] for r in held} for o in out)
json.dump(dict(rep), open(H + "data/heldout_eval_report.json", "w"), indent=1)
print(json.dumps(dict(rep), indent=1)); print("HELDOUT_EVAL_BUILD_DONE")
