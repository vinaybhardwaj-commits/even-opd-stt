"""Round E unbiased scoreboard. Same normaliser/scorer for every system (score_e: numfmt + uroman + phonetic fold + filler drop).
Blocks:
  1 known-text synthetic CER: Sarvam-voiced (tts_sarvam; Saaras home-voice) and Gemini-voiced (tts_gemini; Gemini home-voice)
  2 public human-transcribed CER: Kathbath-noisy + MUCS (hi/kn/te), Eka medical (en/hi)
  3 Even held-out 60: CER vs a LEAVE-SARVAM-OUT panel reference (Opus over Gemini x4 + open models; no Saaras, no D-b)
  4 clinical: drug recall (Rx/entity terms the reference contains), number recall (digits in reference found in hypothesis),
    dose digits (synthetic Rx doses), hallucination on silence/noise (torture halluc, >=3 letters), loops (torture dec windows)
  5 speed (RTF; local GPU for models, API wall latency for Saaras)
usage: scoreboard.py --out R.json --md R.md"""
import argparse, json, os, re, sys, collections, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "panel")); sys.path.insert(0, os.path.join(HERE, "..", "..", "round-d", "serve")); sys.path.insert(0, os.path.join(HERE, "..", "..", "round-d", "eval"))
import panel_rd as P, numfmt, w1_score
from score_e import defill
W = "/workspace/round-e/pilot"; RD = "/workspace/round-d/private/evals"
def rows(p): return {json.loads(l)["id"]: json.loads(l) for l in open(p)} if os.path.exists(p) else {}
def items(s): return [json.loads(l) for l in open(f"{W}/items/{s}.jsonl")]
def nums(t): return re.findall(r"\d+(?:\.\d+)?", numfmt.normalize(t or "").replace(",", ""))
SYS = {  # system -> set -> output file
 "saaras4": {s: f"{W}/out/{s}_saaras4.jsonl" for s in ["tts_sarvam", "tts_gemini", "public", "eka", "heldout", "torture"]},
 "D-b":     {**{s: f"{W}/out_m/out/{s}_db.jsonl" for s in ["tts_sarvam", "tts_gemini", "public", "eka"]},
             "heldout": f"{RD}/D-b_auto_w15_rp115/heldout__clean.jsonl", "halluc": f"{RD}/D-b_auto_w15_rp115/halluc__clean.jsonl", "dec": f"{RD}/D-b_auto_w15_rp115/dec__clean.jsonl"},
 "v0.6":    {**{s: f"{W}/out_m/out/{s}_v06.jsonl" for s in ["tts_sarvam", "tts_gemini", "public", "eka"]},
             "heldout": f"{RD}/v06C1_none_w15_rp115/heldout__clean.jsonl", "halluc": f"{RD}/v06C1_none_w15_rp115/halluc__clean.jsonl", "dec": f"{RD}/v06C1_none_w15_rp115/dec__clean.jsonl"},
 "panel(opus_noS)": {s: f"{W}/fused/{s}__opus_noS.jsonl" for s in ["tts_sarvam", "tts_gemini", "public", "eka"]},
}
def cer_block(sysname, setname, ref=None, sub=None):
    its = items(setname); H = rows(SYS[sysname].get(setname, "")); R = rows(ref) if ref else None
    out = {}
    for L in sorted({i["lang"] for i in its}) + ["all"]:
        ce = cn = 0; n = 0
        for it in its:
            if L != "all" and it["lang"] != L: continue
            if sub and it.get("set") not in sub: continue
            h = (H.get(it["id"]) or {}).get("text"); r = it.get("text") if R is None else (R.get(it["id"]) or {}).get("text")
            if h is None or r is None: continue
            a, b, _, _ = P.rates(defill(r), defill(h), True); ce += a; cn += b; n += 1
        if n: out[L] = {"cer": round(ce / cn, 4), "n": n}
    return out
def clinical(sysname, setname, ref=None):
    its = items(setname); H = rows(SYS[sysname].get(setname, "")); R = rows(ref) if ref else None
    dh = dn = nh = nn = qh = qn = 0
    for it in its:
        h = (H.get(it["id"]) or {}).get("text"); r = it.get("text") if R is None else (R.get(it["id"]) or {}).get("text")
        if h is None or r is None: continue
        for t in (it.get("rx") or {}).get("drugs", []):
            if t and not re.search(r"\d", t) and len(t.split()) <= 3 and P.term_hit(t, r): dn += 1; dh += bool(P.term_hit(t, h))
        hn = collections.Counter(nums(h))
        for x, c in collections.Counter(nums(r)).items(): nn += c; nh += min(c, hn.get(x, 0))
        for d in (it.get("rx") or {}).get("doses", []):
            dg = re.findall(r"\d+(?:\.\d+)?", d)
            if dg: qn += 1; qh += all(g in nums(h) for g in dg)
    f = lambda a, b: round(a / b, 3) if b else None
    return {"drug_recall": f(dh, dn), "drug_n": dn, "number_recall": f(nh, nn), "number_n": nn, "dose_digits": f(qh, qn), "dose_n": qn}
def torture(sysname):
    tm = {json.loads(l)["id"]: json.loads(l) for l in open(f"{W}/items/torture.jsonl")}
    if "torture" in SYS[sysname]:
        T = rows(SYS[sysname]["torture"]); hal = {i: r for i, r in T.items() if tm.get(i, {}).get("set") == "halluc"}; dec = {i: r for i, r in T.items() if tm.get(i, {}).get("set") == "dec"}
    else:
        hal = rows(SYS[sysname].get("halluc", "")); dec = rows(SYS[sysname].get("dec", ""))
    hn = [sum(c.isalpha() for c in (r.get("text") or "")) >= 3 for r in hal.values()]
    lp = [w1_score.seg_flags(r)[0] for r in dec.values()]
    return {"halluc_nonempty": round(sum(hn) / len(hn), 3) if hn else None, "halluc_n": len(hn), "dec_loop": round(sum(lp) / len(lp), 3) if lp else None, "dec_n": len(lp)}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--md", required=True)
    ap.add_argument("--heldout-ref", default=f"{W}/fused/heldout__opus_noS.jsonl"); a = ap.parse_args()
    res = {}
    for s in SYS:
        r = res[s] = {}
        r["tts_sarvam"] = cer_block(s, "tts_sarvam"); r["tts_gemini"] = cer_block(s, "tts_gemini")
        r["public_kathbath_mucs"] = cer_block(s, "public"); r["eka_medical"] = cer_block(s, "eka")
        if s != "panel(opus_noS)":
            r["heldout_vs_noS_panel"] = cer_block(s, "heldout", a.heldout_ref)
            r["clin_heldout"] = clinical(s, "heldout", a.heldout_ref); r["torture"] = torture(s)
        r["clin_tts"] = {k: v for k, v in clinical(s, "tts_sarvam").items()}; r["clin_tts_gemini"] = clinical(s, "tts_gemini"); r["clin_eka"] = clinical(s, "eka")
    json.dump(res, open(a.out, "w"), indent=1)
    L = []
    def row(name, f): L.append("| " + name + " | " + " | ".join(f(res[s]) for s in SYS) + " |")
    L.append("| metric | " + " | ".join(SYS) + " |"); L.append("|---" * (len(SYS) + 1) + "|")
    g = lambda *k: (lambda d: (lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))(_get(d, k)))
    for blk, lab in [("tts_sarvam", "synthetic (Sarvam voice)"), ("tts_gemini", "synthetic (Gemini voice)"), ("public_kathbath_mucs", "public Kathbath+MUCS"), ("eka_medical", "public Eka medical"), ("heldout_vs_noS_panel", "Even held-out vs no-Saaras panel")]:
        for lg in ["en", "hi", "kn", "te", "all"]:
            if any(lg in res[s].get(blk, {}) for s in SYS): row(f"CER {lab} {lg}", g(blk, lg, "cer"))
    for blk in ["clin_heldout", "clin_tts", "clin_tts_gemini", "clin_eka"]:
        for k in ["drug_recall", "number_recall", "dose_digits"]:
            if any(_get(res[s], (blk, k)) is not None for s in SYS): row(f"{k} ({blk})", g(blk, k))
    row("halluc non-empty on silence/noise (53)", g("torture", "halluc_nonempty")); row("loop rate, Dec windows (711)", g("torture", "dec_loop"))
    open(a.md, "w").write("\n".join(L) + "\n"); print("\n".join(L))
def _get(d, k):
    for x in k:
        if not isinstance(d, dict) or x not in d: return None
        d = d[x]
    return d
if __name__ == "__main__": main()
