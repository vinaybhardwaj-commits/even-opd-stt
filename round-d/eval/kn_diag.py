"""Kannada loss diagnosis (counts/rates only; no transcript text written). Compares runs vs a baseline on the frozen-60 kn clips:
  1. error mix (romanised char edit ops: sub / del / ins) and hyp/ref length ratio  -> dropping vs inventing speech
  2. script: Latin share of letters (English words kept in Latin vs transliterated) in ref / hyp / training labels
  3. Saaras-label bias: Saaras v4 (panel member) CER vs panel ref on the same clips, and each run's distance to the Saaras output
  4. data volume: hours and read-speech (ext) hours per language in the training manifest; v4 label vs v0.6 relabel CER by language
usage: kn_diag.py --runs v06C1_none_w30,D-a_auto_w30 --evals private/evals --panel-dir panel --train private/D-a --v06 private/db/v06ct2 --out J"""
import argparse, json, os, sys, glob, collections
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../panel", H + "/../serve"]
import panel
from rapidfuzz.distance import Levenshtein as L
ap = argparse.ArgumentParser()
for k in ("runs", "evals", "panel-dir", "train", "v06", "out", "lang"): ap.add_argument("--" + k, default="")
a = ap.parse_args(); LG = a.lang or "kn"
HO = {r["id"]: r for r in panel.rows(a.panel_dir + "/items_heldout.jsonl")}
REF = {r["id"]: r["text"] for r in panel.rows(a.panel_dir + "/ho_panel.jsonl")}
SA = {r["id"]: r["text"] for r in panel.rows(a.panel_dir + "/ho_saaras.jsonl")}
ids = sorted(i for i, r in HO.items() if r["lang"][:2] == LG and i in REF)
NC = {}
def nr(t):
    if t not in NC: NC[t] = panel.norm(t, True).replace(" ", "")
    return NC[t]
def lat(t): s = [c for c in t or "" if c.isalpha()]; return sum(c.isascii() for c in s) / max(1, len(s))
def agg(get):
    C = collections.Counter(); R = Hh = 0; LS = []
    for i in ids:
        h = get(i)
        if h is None: continue
        r, hh = nr(REF[i]), nr(h); C.update(o.tag for o in L.editops(r, hh)); R += len(r); Hh += len(hh); LS.append(lat(h))
    return {"cer": round(sum(C.values()) / max(R, 1), 4), "sub": round(C["replace"] / max(R, 1), 4), "del": round(C["delete"] / max(R, 1), 4),
            "ins": round(C["insert"] / max(R, 1), 4), "len_ratio": round(Hh / max(R, 1), 3), "latin_share": round(sum(LS) / max(1, len(LS)), 3)}
out = {"lang": LG, "n_clips": len(ids), "ref": {"latin_share": round(sum(lat(REF[i]) for i in ids) / len(ids), 3)}, "runs": {}}
out["saaras_v4_vs_ref"] = agg(lambda i: SA.get(i))
for run in a.runs.split(","):
    hy = {r["id"]: r["text"] for r in panel.rows(glob.glob(f"{a.evals}/{run}/heldout__*.jsonl")[0])}
    m = agg(lambda i: hy.get(i))
    c = [i for i in ids if i in hy and i in SA]
    m["dist_to_saaras"] = round(sum(L.distance(nr(hy[i]), nr(SA[i])) for i in c) / max(1, sum(len(nr(SA[i])) for i in c)), 4); out["runs"][run] = m
    print(run, m, flush=True)
if a.train:
    M = panel.rows(a.train + "/main.jsonl"); E = panel.rows(a.train + "/ext.jsonl") if os.path.exists(a.train + "/ext.jsonl") else []
    hrs = collections.Counter(); lat_tr = collections.defaultdict(list); eh = collections.Counter()
    for r in M:
        l = (r.get("lang") or "?")[:2]; hrs[l] += r.get("dur", 0) / 3600
        if r.get("text") and len(lat_tr[l]) < 20000: lat_tr[l].append(lat(r["text"]))
    for r in E: eh[(r.get("lang") or "?")[:2]] += r.get("dur", 0) / 3600
    out["train"] = {"main_hours": {k: round(v, 1) for k, v in hrs.items()}, "ext_hours": {k: round(v, 1) for k, v in eh.items()},
                    "label_latin_share": {k: round(sum(v) / len(v), 3) for k, v in lat_tr.items()}}
    if a.v06:
        V = {}
        for f in glob.glob(a.v06 + "/*.jsonl"):
            for l in open(f):
                try: r = json.loads(l); V[r["id"]] = r.get("text") or ""
                except Exception: pass
        cer = collections.defaultdict(lambda: [0, 0]); vl = collections.defaultdict(list); k = 0
        for r in M:
            l = (r.get("lang") or "?")[:2]
            if not r.get("text") or r["id"] not in V or len(vl[l]) >= 1500: continue
            e, n, _, _ = panel.rates(r["text"], V[r["id"]], True); cer[l][0] += e; cer[l][1] += n; vl[l].append(lat(V[r["id"]]))
        out["train"]["v4_label_vs_v06_cer_sample"] = {k: round(e / max(n, 1), 4) for k, (e, n) in cer.items()}
        out["train"]["v06_relabel_latin_share"] = {k: round(sum(v) / len(v), 3) for k, v in vl.items()}
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
