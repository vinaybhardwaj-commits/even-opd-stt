"""Score the week-1 shadow-decoder passes with the stt-torture score.py logic (same loopy(), halluc non-empty = >=3 letters,
same decimal_lost regex, same num_found digits path). Counts and rates only; no transcript text in the output.
usage: w1_score.py --out OUTDIR --tts-manifest tts/manifest.json [--baseline name=allres_dir ...] > report.json
OUTDIR/<pass>/<set>__clean.jsonl as written by w1_measure.py (sets: halluc, tts, dec)."""
import argparse, collections, json, os, re, zlib, glob
NATIVE_DIG = str.maketrans("०१२३४५६७८९೦೧೨೩೪೫೬೭೮೯౦౧౨౩౪౫౬౭౮౯", "0123456789" * 3)
def cratio(t): b = t.encode(); return len(b) / max(1, len(zlib.compress(b)))
def has_repeat(t, k=4):
    w = t.split()
    for n in range(1, 9):
        for i in range(0, max(0, len(w) - n * k + 1)):
            g = w[i:i + n]
            if all(w[i + j * n:i + (j + 1) * n] == g for j in range(1, k)): return True
    return False
def loopy(rec):
    t = rec.get("raw") or rec.get("text") or ""
    return bool(t) and ((len(t) >= 100 and cratio(t) > 2.4) or has_repeat(t))
def rate(a): a = [x for x in a if x is not None]; return {"rate": round(sum(a) / len(a), 4), "n": len(a), "k": int(sum(a))} if a else None
def load(p):
    d = {}
    if os.path.exists(p):
        for l in open(p):
            try: x = json.loads(l)
            except Exception: continue
            if "id" in x and not x.get("skipped"): d[x["id"]] = x
    return d
def seg_flags(r):
    """window-level loop/cap: any segment (or the row) loopy / at the token cap."""
    segs = r.get("segs") or []
    cap = bool(r.get("cap")) or any(s.get("hit_token_cap") or s.get("cap") for s in segs)
    lp = loopy(r) or any(loopy({"raw": s.get("raw") or s.get("text")}) for s in segs)
    return lp, cap

def score_set(d, sn, TM, ids=None):
    out = collections.defaultdict(list)
    for i, r in d.items():
        if ids is not None and i not in ids: continue
        t = r.get("text") or ""
        lp, cap = seg_flags(r); out["loop"].append(lp); out["cap"].append(cap)
        if sn == "halluc":
            out["nonempty"].append(sum(c.isalpha() for c in t) >= 3)
        elif sn == "tts":
            m = TM.get(i)
            if not m or m.get("kind") != "rx": continue
            tt = t.translate(NATIVE_DIG)
            for ds in m["doses"]:
                v = ds.split()[0]
                if "." in v:
                    out["decimal_lost"].append(bool(re.search(r"(?<![\d.])0\s+" + v.split(".")[1] + r"(?!\d)", tt)) and v not in tt)
                    out["decimal_kept"].append(v in tt)
                digits = re.findall(r"\d+(?:\.\d+)?", tt.replace(",", ""))
                out["dose_digit"].append(v in digits or (v.startswith("0.") and ("." + v[2:]) in tt))
        elif sn == "dec":
            out["empty"].append(not t.strip())
            for s in r.get("segs") or []:
                if s.get("engine"): out["engine_" + s["engine"]].append(True)
    res = {k: rate(v) for k, v in out.items() if not k.startswith("engine_")}
    eng = collections.Counter(k[7:] for k, v in out.items() if k.startswith("engine_") for _ in v)
    if eng: res["windows_by_engine"] = dict(eng)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--tts-manifest", required=True)
    ap.add_argument("--baseline", action="append", default=[]); a = ap.parse_args()
    TM = {m["id"]: m for m in json.load(open(a.tts_manifest))}
    passes = {os.path.basename(p): p for p in sorted(glob.glob(a.out + "/*")) if os.path.isdir(p)}
    D = {pn: {sn: load(f"{p}/{sn}__clean.jsonl") for sn in ("halluc", "tts", "dec")} for pn, p in passes.items()}
    for b in a.baseline:
        n, p = b.split("=", 1); D[n] = {sn: load(f"{p}/{sn}__clean.jsonl") for sn in ("halluc", "tts")}
    rep = {}
    for sn in ("halluc", "tts", "dec"):
        common = None
        for pn in D:
            if D[pn].get(sn): common = set(D[pn][sn]) if common is None else common & set(D[pn][sn])
        for pn in D:
            if D[pn].get(sn): rep.setdefault(pn, {})[sn] = score_set(D[pn][sn], sn, TM, common)
        rep.setdefault("_common_n", {})[sn] = len(common or [])
    print(json.dumps(rep, indent=1))
