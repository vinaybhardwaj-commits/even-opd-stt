"""Round D phase-2 scorer v2 (counts/rates only, no transcript text in outputs).
Per run: held-out (frozen 60, panel reference) CER/WER romanised per language + clean-audio subset (SNR >= median) + drug recall
(Rx drugs heard in the reference; signed-Rx clips rdh-00/01/34/35/50 reported separately) + number/dose recall (digits in the reference);
dev (selection set; Saaras-v4-aligned row labels) CER per language; torture: halluc non-empty, tts CER + decimals lost + dose digits, dec loop/cap.
Every metric has a cluster bootstrap 95% CI (held-out: clip; dev/dec: consult; tts/halluc: item). Comparisons vs a baseline run are
PAIRED bootstraps on common ids -> win / tie / loss decided by whether the 95% CI of the difference excludes 0.
usage: score_v2.py --evals DIR --panel-dir P --dev-manifest D --tts-manifest T --baseline TAG [--dev-baseline TAG] --out J --md M"""
import argparse, json, os, sys, re, glob, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../panel", H + "/../serve"]
import panel, w1_score, numfmt
ap = argparse.ArgumentParser()
for k in ("evals", "panel-dir", "dev-manifest", "tts-manifest", "baseline", "dev-baseline", "out", "md", "snr"): ap.add_argument("--" + k, default="")
ap.add_argument("--B", type=int, default=2000); a = ap.parse_args()
SIGNED = {"rdh-00", "rdh-01", "rdh-34", "rdh-35", "rdh-50"}
HO = {r["id"]: r for r in panel.rows(a.panel_dir + "/items_heldout.jsonl")}; REF = {r["id"]: r["text"] for r in panel.rows(a.panel_dir + "/ho_panel.jsonl")}
TTS = {r["id"]: r for r in panel.rows(a.panel_dir + "/items_tts.jsonl")}; TM = {m["id"]: m for m in json.load(open(a.tts_manifest))}
DEV = {r["id"]: r for r in panel.rows(a.dev_manifest)} if a.dev_manifest else {}
TOR = {r["id"]: r for r in panel.rows(a.panel_dir + "/../private/tp/torture_pack/manifest.jsonl")} if os.path.exists(a.panel_dir + "/../private/tp/torture_pack/manifest.jsonl") else {}
# ---- clean-audio subset for the held-out set: SNR proxy = p95 - p10 of 50 ms frame RMS (dB), clean = >= median
SNRF = a.snr or a.panel_dir + "/../private/heldout/snr.json"
if not os.path.exists(SNRF):
    import soundfile as sf; S = {}
    for i, r in HO.items():
        x, sr = sf.read(r["wav"], dtype="float32"); x = x if x.ndim == 1 else x.mean(1); f = int(0.05 * sr)
        e = 20 * np.log10(np.sqrt(np.mean(x[: len(x) // f * f].reshape(-1, f) ** 2, 1)) + 1e-6); S[i] = float(np.percentile(e, 95) - np.percentile(e, 10))
    json.dump(S, open(SNRF, "w"))
SNR = json.load(open(SNRF)); MED = float(np.median(list(SNR.values()))); CLEAN = {i for i, v in SNR.items() if v >= MED}
GENERIC = re.compile(r"\b(other|medicine|medicines|syrup|tablet|antibiotic|antibiotics|vaccine|drops|cream|ointment)\b", re.I)
def drugs(r): return [d for d in (r.get("rx") or {}).get("drugs", []) if d and not re.search(r"\d", d) and len(d.split()) <= 3 and not (GENERIC.search(d) and len(d.split()) > 1)]
def nums(t): return re.findall(r"\d+(?:\.\d+)?", numfmt.normalize(t or "").replace(",", ""))
# ---- per-item units: each metric = ratio of sums over items -> unit (num, den) per item
def ho_units(hy):
    U = collections.defaultdict(dict)
    for i, r in HO.items():
        h = (hy.get(i) or {}).get("text"); ref = REF.get(i)
        if h is None or ref is None: continue
        ce, cn, we, wn = panel.rates(ref, h, True); L = r["lang"]
        for g in (L, "all") + (("clean_" + L, "clean_all") if i in CLEAN else ()): U["cer_" + g][i] = (ce, cn); U["wer_" + g][i] = (we, wn)
        dr = [d for d in drugs(r) if panel.term_hit(d, ref)]
        if dr:
            k = sum(bool(panel.term_hit(d, h)) for d in dr); U["drug_recall"][i] = (k, len(dr))
            if i in SIGNED: U["drug_recall_signedRx"][i] = (k, len(dr))
        rn = collections.Counter(nums(ref)); hn = collections.Counter(nums(h))
        if rn: U["number_recall"][i] = (sum(min(c, hn[n]) for n, c in rn.items()), sum(rn.values()))
        if hy[i].get("lang"): U["lid_acc"][i] = (hy[i]["lang"] == L, 1)
    return U
def dev_units(hy):
    U = collections.defaultdict(dict)
    for i, h in hy.items():
        r = DEV.get(i)
        if not r: continue
        L = r["lang"][:2]; ref = r.get("text") or ""
        if not ref: U["dev_empty_nonempty"][i] = (sum(c.isalpha() for c in h.get("text") or "") >= 3, 1); continue
        ce, cn, _, _ = panel.rates(ref, h.get("text") or "", True)
        for g in (L, "all"): U["dev_cer_" + g][i] = (ce, cn)
    return U
def tor_units(d, sn):
    U = collections.defaultdict(dict)
    for i, r in d.items():
        t = r.get("text") or ""; lp, cap = w1_score.seg_flags(r)
        if sn == "halluc": U["halluc_nonempty"][i] = (sum(c.isalpha() for c in t) >= 3, 1)
        elif sn == "dec": U["dec_loop"][i] = (lp, 1); U["dec_cap"][i] = (cap, 1)
        elif sn == "tts":
            it = TTS.get(i)
            if it:
                ce, cn, _, _ = panel.rates(it["text"], t, True)
                for g in (it["lang"], "all"): U["tts_cer_" + g][i] = (ce, cn)
            m = TM.get(i)
            if m and m.get("kind") == "rx":
                tt = t.translate(w1_score.NATIVE_DIG); dl = dk = 0; dd = 0
                for ds in m["doses"]:
                    v = ds.split()[0]
                    if "." in v: dl += bool(re.search(r"(?<![\d.])0\s+" + v.split(".")[1] + r"(?!\d)", tt)) and v not in tt; dk += 1
                    dd += v in re.findall(r"\d+(?:\.\d+)?", tt.replace(",", ""))
                if dk: U["tts_decimal_lost"][i] = (dl, dk)
                if m["doses"]: U["tts_dose_digit"][i] = (dd, len(m["doses"]))
                if m.get("drugs"): U["tts_drug_recall"][i] = (sum(bool(panel.term_hit(x, t)) for x in m["drugs"]), len(m["drugs"]))
    return U
def cluster(set_, i):
    if set_ in ("dev",): return i.split("_")[0]
    if set_ == "dec": return ((TOR.get(i) or {}).get("meta") or {}).get("consult_uid", i)
    return i
LOWER_BETTER = lambda m: not any(k in m for k in ("recall", "lid_acc", "dose_digit"))
def boot(u, ids, cl, B, rng_seed=0):
    cs = sorted({cl[i] for i in ids}); idx = {c: [i for i in ids if cl[i] == c] for c in cs}
    num = np.array([sum(float(u[i][0]) for i in idx[c]) for c in cs]); den = np.array([sum(float(u[i][1]) for i in idx[c]) for c in cs])
    rng = np.random.default_rng(rng_seed); S = rng.integers(0, len(cs), (B, len(cs)))
    return num, den, S
def summarize(u, set_):
    ids = sorted(u); cl = {i: cluster(set_, i) for i in ids}
    if not ids: return None
    num, den, S = boot(u, ids, cl, a.B); pt = num.sum() / max(den.sum(), 1e-9); bs = num[S].sum(1) / np.maximum(den[S].sum(1), 1e-9)
    return {"v": round(float(pt), 4), "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], "n_items": len(ids), "n_clusters": len(set(cl.values()))}
def paired(ux, ub, set_, m):
    ids = sorted(set(ux) & set(ub))
    if len(ids) < 3: return None
    cl = {i: cluster(set_, i) for i in ids}; cs = sorted(set(cl.values())); idx = {c: [i for i in ids if cl[i] == c] for c in cs}
    agg = lambda u: (np.array([sum(float(u[i][0]) for i in idx[c]) for c in cs]), np.array([sum(float(u[i][1]) for i in idx[c]) for c in cs]))
    nx, dx = agg(ux); nb, db = agg(ub); S = np.random.default_rng(1).integers(0, len(cs), (a.B, len(cs)))
    d = nx[S].sum(1) / np.maximum(dx[S].sum(1), 1e-9) - nb[S].sum(1) / np.maximum(db[S].sum(1), 1e-9)
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)); pt = nx.sum() / max(dx.sum(), 1e-9) - nb.sum() / max(db.sum(), 1e-9)
    better = (hi < 0) if LOWER_BETTER(m) else (lo > 0); worse = (lo > 0) if LOWER_BETTER(m) else (hi < 0)
    return {"diff": round(float(pt), 4), "ci": [round(lo, 4), round(hi, 4)], "wtl": "win" if better else "loss" if worse else "tie", "n_clusters": len(cs)}
UNITS = {}
for d in sorted(glob.glob(a.evals + "/*/")):
    tag = os.path.basename(d.rstrip("/")); U = {}
    ld = lambda sn: {x["id"]: x for x in panel.rows(d + sn + "__clean.jsonl")} if os.path.exists(d + sn + "__clean.jsonl") else None
    if ld("heldout"): U.update({("heldout", k): v for k, v in ho_units(ld("heldout")).items()})
    if ld("dev"): U.update({("dev", k): v for k, v in dev_units(ld("dev")).items()})
    for sn in ("halluc", "tts", "dec"):
        if ld(sn): U.update({(sn, k): v for k, v in tor_units(ld(sn), sn).items()})
    UNITS[tag] = U
R = {"_meta": {"snr_median_db": round(MED, 2), "clean_clips": len(CLEAN), "bootstrap_B": a.B}}
for tag, U in UNITS.items():
    R[tag] = {"metrics": {f"{s}:{m}": summarize(u, s) for (s, m), u in sorted(U.items())}}
    for bt in (a.baseline, a.dev_baseline):
        if bt and bt != tag and bt in UNITS:
            R[tag]["vs_" + bt] = {f"{s}:{m}": paired(u, UNITS[bt].get((s, m), {}), s, m) for (s, m), u in sorted(U.items()) if (s, m) in UNITS[bt]}
json.dump(R, open(a.out, "w"), indent=1)
if a.md:
    L = []
    for tag in UNITS:
        L += [f"### {tag}", "| metric | value [95% CI] | " + " | ".join(f"vs {b}: diff [CI] W/T/L" for b in (a.baseline, a.dev_baseline) if b and b != tag and b in UNITS) + " |", "|---|---|" + "---|" * len([b for b in (a.baseline, a.dev_baseline) if b and b != tag and b in UNITS])]
        for k, v in R[tag]["metrics"].items():
            if not v: continue
            row = f"| {k} | {v['v']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] (n={v['n_clusters']}) |"
            for b in (a.baseline, a.dev_baseline):
                if b and b != tag and b in UNITS:
                    p = (R[tag].get("vs_" + b) or {}).get(k); row += f" {p['diff']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] **{p['wtl']}** |" if p else " - |"
            L.append(row)
        L.append("")
    open(a.md, "w").write("\n".join(L)); print("\n".join(L))
