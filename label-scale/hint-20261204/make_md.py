import json, os, sys
sys.dont_write_bytecode = True
W = os.path.expanduser("~/oc/fable/hint-20261204"); R = json.load(open(W + "/results.json")); P = R["primary_boost"]; M = R["main"]
f = lambda x: "n/a" if x is None else f"{x:.3f}"
def ci(d): return "n/a" if not d else f"{d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
L = []
L.append("## Per-arm results (52 consults with >= 1 Rx drug token; spoken-drug recall, scorer v2)\n")
L.append("| arm | what | recall | found/entities | kn | hi | te | false insertions / consult | insertion rate (inserted / unsupported hint tokens) |")
L.append("|---|---|---|---|---|---|---|---|---|")
names = {"A": "codemix baseline (existing transcripts)", "B": "IndicConformer CTC greedy, no hints", "B0": "IndicConformer CTC beam, no hints (beam control)",
         "E0": "Saaras v4 codemix re-run on the mp3, no keyterms", "E_true": "Saaras v4 codemix + keyterms = this patient's Rx", "E_ctl": "Saaras v4 codemix + keyterms = other patient's Rx",
         "SPAM_true": "NO-AUDIO CEILING: baseline words + all true hint tokens appended", "SPAM_ctl": "baseline words + all control hint tokens appended"}
for b in ["1.5", "3.0", "5.0", "8.0"]:
    names[f"C_{b}"] = f"IndicConformer boosted, THIS patient's Rx, boost {b}" + (" (PRIMARY)" if b == P else "")
    names[f"D_{b}"] = f"IndicConformer boosted, OTHER patient's Rx (control), boost {b}" + (" (PRIMARY)" if b == P else "")
order = ["A", "B", "B0", f"C_{P}", f"D_{P}", "E0", "E_true", "E_ctl", "SPAM_true", "SPAM_ctl"] + [f"{x}_{b}" for b in ["1.5", "5.0", "8.0"] for x in "CD"]
for a in order:
    v = M["arms"].get(a)
    if not v: L.append(f"| {a} | {names.get(a, a)} | not run | | | | | | |"); continue
    bl = v["recall_by_lang"]
    L.append(f"| {a} | {names.get(a, a)} | **{f(v['recall'])}** | {v['found']}/{v['entities']} | {f(bl['kn'])} | {f(bl['hi'])} | {f(bl['te'])} | {v['ins_per_consult']:.2f} | {f(v['ins_rate_given_unsupported'])} |")
L.append("\n## Paired differences in recall (consult-resampling bootstrap, 2000 draws, seed 7; delta [95% CI])\n")
L.append("| contrast | delta recall |"); L.append("|---|---|")
for k, v in M["diffs"].items(): L.append(f"| {k} | {ci(v)} |")
L.append("\n## Paired differences in false insertions per consult\n"); L.append("| contrast | delta insertions/consult |"); L.append("|---|---|")
for k, v in M["ins_diffs"].items(): L.append(f"| {k} | {ci(v)} |")
g = R["gate"]
L.append(f"\n## Gate (pre-stated): C-A lower CI > 0 AND C-D lower CI > 0 AND C false insertions/consult <= 0.2\n\n- C-A lower CI > 0: **{g['C-A lower CI > 0']}**\n- C-D lower CI > 0: **{g['C-D lower CI > 0']}**\n- C false insertions/consult = {g['C ins/consult']:.3f} (<= 0.2): **{g['C false insertions/consult <= 0.2']}**\n- Verdict: **{'PASS' if g['PASS'] else 'FAIL'}**\n")
if "extras" in R:
    X = R["extras"]; L.append(f"## Extras (brand names read from plan_of_management free text; {X['n_consults']} consults; FLAGGED, separate, descriptive only)\n"); L.append("| arm | recall | found/entities |"); L.append("|---|---|---|")
    for a, v in X["summary"]["arms"].items(): L.append(f"| {a} | {f(v['recall']) if v else 'n/a'} | {v['found']}/{v['entities']} |" if v else f"| {a} | not run | |")
    for k, v in X["summary"]["diffs"].items(): L.append(f"\n{k}: {ci(v)}")
open(W + "/RESULTS_tables.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
