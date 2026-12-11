"""Build results/phase2_results.{json,md} from scorer-v2 JSONs (counts/rates only). usage: make_results.py --w15 S115.json --w30 S30.json --out results/phase2_results"""
import argparse, json
ap = argparse.ArgumentParser(); [ap.add_argument("--" + k) for k in ("w15", "w30", "out", "speed", "runs15", "runs30")]; a = ap.parse_args()
K = ["heldout:cer_all", "heldout:cer_en", "heldout:cer_hi", "heldout:cer_kn", "heldout:cer_te", "heldout:cer_clean_all", "heldout:lid_acc", "heldout:drug_recall",
     "heldout:drug_recall_signedRx", "heldout:number_recall", "dec:dec_loop", "halluc:halluc_nonempty", "tts:tts_cer_all", "tts:tts_dose_digit", "tts:tts_decimal_lost"]
DEV = ["dev:dev_cer_all", "dev:dev_cer_en", "dev:dev_cer_hi", "dev:dev_cer_kn", "dev:dev_cer_te", "dev:dev_empty_nonempty"]
out = {"decoder_note": "CT2 float16 greedy, cap 440, CR retry T=0.2, collapse(); w15 = 10-15 s quiet cuts, w30 = 20-27.5 s; rp = CT2 repetition_penalty; same decoder for baseline and candidates",
       "ci_note": "paired cluster bootstrap B=2000 (held-out by clip, dev/dec by consult, tts/halluc by item); W/T/L = 95% CI of the difference excludes 0", "configs": {}}
md = ["# Round D phase 2 results (counts/rates only)", "", out["decoder_note"] + ".", out["ci_note"] + ".", ""]
for name, path in (("w15", a.w15), ("w30", a.w30)):
    if not path: continue
    R = json.load(open(path))
    for t, r in R.items():
        if t.startswith("dev_"): continue
        keep = (a.runs15 if name == "w15" else a.runs30)
        if keep and t not in keep.split(","): continue
        vs = [k for k in r if k.startswith("vs_") and not k.startswith("vs_dev_")]
        row = {k: {"v": r["metrics"][k]["v"], "ci": r["metrics"][k].get("ci")} for k in K if k in r["metrics"]}
        if vs:
            for k in row:
                d = (r[vs[0]] or {}).get(k) or {}
                if d.get("diff") is not None: row[k].update({"diff": d["diff"], "diff_ci": d["ci"], "wtl": d["wtl"]})
        out["configs"].setdefault(name, {})[t] = {"vs": vs[0][3:] if vs else None, "metrics": row}
    for t, r in R.items():
        if t.startswith("dev_"): out.setdefault("dev", {})[t] = {k: r["metrics"][k]["v"] for k in DEV if k in r["metrics"]}
def cell(m):
    s = "%.4f" % m["v"] if isinstance(m["v"], float) else str(m["v"])
    if "wtl" in m: s += " (%s %+.4f [%+.4f, %+.4f])" % (m["wtl"][0].upper(), m["diff"], m["diff_ci"][0], m["diff_ci"][1])
    return s
for name, C in out["configs"].items():
    md += ["## " + name, ""]
    runs = sorted(C)
    md += ["| metric | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    for k in K:
        md.append("| %s | " % k + " | ".join(cell(C[t]["metrics"][k]) if k in C[t]["metrics"] else "-" for t in runs) + " |")
    md += ["", "baseline per run: " + ", ".join("%s vs %s" % (t, C[t]["vs"]) for t in runs if C[t]["vs"]), ""]
if out.get("dev"):
    md += ["## dev (selection set; Saaras-v4-aligned labels; CER rom)", "", "| run | all | en | hi | kn | te | empty->nonempty |", "|---|---|---|---|---|---|---|"]
    for t in sorted(out["dev"]): md.append("| %s | " % t + " | ".join(str(out["dev"][t].get(k, "-")) for k in DEV) + " |")
if a.speed:
    out["speed"] = json.load(open(a.speed)); md += ["", "## speed", "", "```", json.dumps(out["speed"], indent=1), "```"]
json.dump(out, open(a.out + ".json", "w"), indent=1); open(a.out + ".md", "w").write("\n".join(md) + "\n"); print("wrote", a.out)
