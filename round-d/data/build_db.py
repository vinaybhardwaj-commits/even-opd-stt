"""D-b label fusion (no human labels anywhere). Inputs: D-a main (row text = Saaras v4 aligned label), v0.6 C1 cap-440 relabel (CT2),
Saaras v3 relabel of the disagreement rows, Opus fusion of three-way splits. Agreement = romanised CER <= 0.15 (panel.py norm, rom=True).
  agree : v4 vs v0.6 -> OUT/agree.jsonl (ids, cer) + OUT/disagree.jsonl (full rows for audio export)
  vote  : v4/v3/v0.6 on disagreements -> OUT/voted.jsonl (id, text, how) + OUT/split3.jsonl (rows for Opus)
  build : D-b main = agree rows (v4 label) + voted rows + Opus-fused rows (high/medium) ; empty rows and #w2 duplicates follow their source row
Counts only are printed; files with text stay in the private dir."""
import argparse, json, os, sys, glob, collections
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "panel")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serve"))
import panel
TH = 0.15
def rows(p): return [json.loads(l) for l in open(p) if l.strip()]
def rcer(pair):
    a, b = pair
    if not (a or "").strip() and not (b or "").strip(): return 0.0
    ra, rb = panel.norm(a, True).replace(" ", ""), panel.norm(b, True).replace(" ", "")
    return panel.ed(ra, rb) / max(len(ra), 1)
def load_dir(d):
    out = {}
    for f in sorted(glob.glob(d + "/*.jsonl")):
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            if r.get("text") is not None: out[r["id"]] = r
    return out
def base(rid): return rid.split("#")[0]
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--main"); ap.add_argument("--v06"); ap.add_argument("--v3"); ap.add_argument("--fused", default="")
ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--hints", default=""); ap.add_argument("--route-min", type=float, default=0.02); a = ap.parse_args()
def term_flags(job):
    """clinical-term check for one voted row: hint terms (the consult's own Scribe/Rx terms) heard by v0.6 but by neither Saaras, and vice versa"""
    rid, v4, v3, v06, hints = job
    hit = lambda t, x: bool(panel.term_hit(t, x or ""))
    v06_only = [t for t in hints if hit(t, v06) and not hit(t, v4) and not hit(t, v3)]
    saaras_only = [t for t in hints if hit(t, v4) and hit(t, v3) and not hit(t, v06)]
    return rid, v06_only, saaras_only
M = rows(a.main); src = [r for r in M if r.get("text") and "dup_of" not in r and "#" not in r["id"]]
if a.cmd == "agree":
    V = load_dir(a.v06); have = [r for r in src if r["id"] in V]
    with Pool(a.procs) as p: C = p.map(rcer, [(r["text"], V[r["id"]]["text"]) for r in have], chunksize=200)
    with open(a.out + "/agree.jsonl", "w") as fa, open(a.out + "/disagree.jsonl", "w") as fd:
        for r, c in zip(have, C):
            if c <= TH: fa.write(json.dumps({"id": r["id"], "cer": round(c, 4)}) + "\n")
            else: fd.write(json.dumps(r, ensure_ascii=False) + "\n")
    nd = sum(c > TH for c in C); hd = sum(r["dur"] for r, c in zip(have, C) if c > TH) / 3600
    by = collections.Counter(r["lang"] for r, c in zip(have, C) if c > TH)
    print(json.dumps({"src_rows": len(src), "with_v06": len(have), "agree": len(have) - nd, "disagree": nd, "disagree_h": round(hd, 1), "disagree_by_lang": by}))
elif a.cmd == "vote":
    V = load_dir(a.v06); T = {r["id"]: r for r in rows(a.v3) if r.get("text") is not None}
    D = [r for r in rows(a.out + "/disagree.jsonl") if r["id"] in T]
    pairs = [(r["text"], T[r["id"]]["text"]) for r in D] + [(T[r["id"]]["text"], V[r["id"]]["text"]) for r in D] + [(r["text"], V[r["id"]]["text"]) for r in D]
    with Pool(a.procs) as p: C = p.map(rcer, pairs, chunksize=200)
    n = len(D); how = collections.Counter()
    with open(a.out + "/voted.jsonl", "w") as fv, open(a.out + "/split3.jsonl", "w") as fs:
        for k, r in enumerate(D):
            c43, c3v = C[k], C[n + k]
            if c43 <= TH: t, h = r["text"], "v4~v3"
            elif c3v <= TH: t, h = T[r["id"]]["text"], "v3~v06"
            else:
                fs.write(json.dumps({"id": r["id"], "uid": r.get("uid"), "lang": r["lang"], "dur": r["dur"], "v4": r["text"], "v3": T[r["id"]]["text"], "v06": V[r["id"]]["text"]}, ensure_ascii=False) + "\n")
                how["split3"] += 1; continue
            how[h] += 1; fv.write(json.dumps({"id": r["id"], "text": t, "how": h}, ensure_ascii=False) + "\n")
    print(json.dumps({"disagree_with_v3": n, **how}))
elif a.cmd == "terms":
    # Vinay 11 Dec: v3 and v4 share a vendor, so their errors on drug / English clinical terms may be correlated. For rows where the
    # v4~v3 majority overruled v0.6, count consult-hint terms only v0.6 heard; if that is meaningfully frequent, route those rows to Opus.
    import random
    H = {}
    for l in open(a.hints):
        r = json.loads(l); H[r["consult_uid"]] = [h for h in dict.fromkeys(r.get("hints", [])) if len(h) >= 4][:30]
    V = load_dir(a.v06); T = {r["id"]: r for r in rows(a.v3) if r.get("text") is not None}; Mi = {r["id"]: r for r in src}
    VO = [r for r in rows(a.out + "/voted.jsonl") if r["how"] == "v4~v3"]
    jobs = [(r["id"], Mi[r["id"]]["text"], T[r["id"]]["text"], V[r["id"]]["text"], H.get(Mi[r["id"]].get("uid"), [])) for r in VO]
    with Pool(a.procs) as p: F = p.map(term_flags, jobs, chunksize=50)
    flag = {rid: (vo, so) for rid, vo, so in F}
    n_v06 = sum(bool(vo) for vo, so in flag.values()); n_sa = sum(bool(so) for vo, so in flag.values()); rate = n_v06 / max(1, len(VO))
    route = rate >= a.route_min
    smp = random.Random(0).sample([rid for rid, (vo, so) in flag.items() if vo], min(20, n_v06))
    with open(a.out + "/term_flags.jsonl", "w") as f:
        for rid, (vo, so) in flag.items():
            if vo or so: f.write(json.dumps({"id": rid, "v06_only_terms": vo, "saaras_only_terms": so}, ensure_ascii=False) + "\n")
    keep = []
    with open(a.out + "/voted_final.jsonl", "w") as fv, open(a.out + "/split3.jsonl", "a") as fs:
        for r in rows(a.out + "/voted.jsonl"):
            if route and r["id"] in flag and flag[r["id"]][0]:
                m = Mi[r["id"]]; fs.write(json.dumps({"id": r["id"], "uid": m.get("uid"), "lang": m["lang"], "dur": m["dur"], "v4": m["text"], "v3": T[r["id"]]["text"], "v06": V[r["id"]]["text"], "routed": "term"}, ensure_ascii=False) + "\n")
            else: fv.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"v4v3_majority_rows": len(VO), "rows_v06_only_hint_term": n_v06, "rate": round(rate, 4), "rows_saaras_only_hint_term": n_sa,
                      "routed_to_opus": n_v06 if route else 0, "sample": [{"id": i, "v06_only_terms": flag[i][0]} for i in smp]}, ensure_ascii=False))
elif a.cmd == "build":
    AG = {r["id"] for r in rows(a.out + "/agree.jsonl")}
    VO = {r["id"]: r["text"] for r in rows(a.out + ("/voted_final.jsonl" if os.path.exists(a.out + "/voted_final.jsonl") else "/voted.jsonl"))}
    FU = {r["id"]: r["text"] for r in rows(a.fused) if r.get("confidence") in ("high", "medium") and (r.get("text") or "").strip()} if a.fused else {}   # empty / low-confidence fusions are dropped, not turned into empty targets
    os.makedirs(a.out + "/D-b", exist_ok=True); st = collections.Counter(); keep = {}
    for r in src:
        i = r["id"]
        if i in AG: keep[i] = r["text"]; st["agree_v4"] += 1
        elif i in VO: keep[i] = VO[i]; st["voted"] += 1
        elif i in FU: keep[i] = FU[i]; st["opus"] += 1
        else: st["dropped"] += 1
    with open(a.out + "/D-b/main.jsonl", "w") as f:
        for r in M:
            if not r.get("text"): f.write(json.dumps(r, ensure_ascii=False) + "\n"); st["empty_kept"] += 1; continue
            b = r.get("dup_of") or base(r["id"])
            if b in keep: f.write(json.dumps({**r, "text": keep[b], "label_src": "D-b"}, ensure_ascii=False) + "\n"); st["rows_out"] += 1
    print(json.dumps(st))
