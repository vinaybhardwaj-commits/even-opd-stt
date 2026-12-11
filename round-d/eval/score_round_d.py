"""Score Round D phase-2 eval outputs (downloaded from grokbot-round-d:/eval/<tag>/) - counts and rates only, no transcript text.
  heldout: romanised CER/WER vs the frozen panel reference (panel.py score logic), per language; Rx drug recall; script share; language-ID accuracy
  tts:     romanised CER vs the known synthetic text, per language (panel.py score --ref text); decimals/doses (w1_score logic)
  halluc:  non-empty (>=3 letters) rate; dec: loop / cap / empty rates (w1_score logic)
usage: score_round_d.py --evals DIR(with <tag>/ subdirs) --panel-dir /workspace/round-d/panel --tts-manifest M --out results/phase2_results.json [--md results/phase2_results.md]"""
import argparse, json, os, sys, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "panel")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serve"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panel, w1_score
ap = argparse.ArgumentParser(); ap.add_argument("--evals"); ap.add_argument("--panel-dir"); ap.add_argument("--tts-manifest"); ap.add_argument("--out"); ap.add_argument("--md", default="")
a = ap.parse_args()
HO = panel.rows(a.panel_dir + "/items_heldout.jsonl"); TTS = panel.rows(a.panel_dir + "/items_tts.jsonl")
TM = {m["id"]: m for m in json.load(open(a.tts_manifest))}
REF = a.panel_dir + "/ho_panel.jsonl"; R = {}
for d in sorted(glob.glob(a.evals + "/*/")):
    tag = os.path.basename(d.rstrip("/")); r = {}
    if os.path.exists(d + "heldout__clean.jsonl"):
        tmp = "/tmp/_rd_score.json"; panel.score(HO, {"panel": REF, tag: d + "heldout__clean.jsonl"}, "panel", tmp)
        r["heldout"] = json.load(open(tmp))["members"][tag]
        hy = {x["id"]: x for x in panel.rows(d + "heldout__clean.jsonl")}
        lid = [(hy[i["id"]].get("lang") == i["lang"]) for i in HO if i["id"] in hy and hy[i["id"]].get("lang")]
        r["heldout_lid_acc"] = round(sum(lid) / len(lid), 4) if lid else None
        r["heldout_cap_chunks"] = sum(s.get("cap", False) for x in hy.values() for s in x.get("segs", []))
        r["heldout_loop_clips"] = sum(w1_score.seg_flags(x)[0] for x in hy.values())
    if os.path.exists(d + "tts__clean.jsonl"):
        tmp = "/tmp/_rd_score.json"; panel.score(TTS, {tag: d + "tts__clean.jsonl"}, "text", tmp); r["tts_cer"] = json.load(open(tmp))["members"][tag]
    for sn in ("halluc", "tts", "dec"):
        p = d + sn + "__clean.jsonl"
        if os.path.exists(p): r["torture_" + sn] = w1_score.score_set(w1_score.load(p), sn, TM)
    R[tag] = r
json.dump(R, open(a.out, "w"), indent=1)
if a.md:
    L = ["| run | lang | held-out CER (rom) | WER (rom) | Rx recall | script ok | n |", "|---|---|---|---|---|---|---|"]
    for t, r in R.items():
        for lg in ("en", "hi", "kn", "te", "all"):
            h = (r.get("heldout") or {}).get(lg)
            if h: L.append(f"| {t} | {lg} | {h['cer_rom']:.3f} | {h['wer_rom']:.3f} | {h['rx_drug_recall'] if h['rx_drug_recall'] is not None else '-'} | {h['script_ok'] if h['script_ok'] is not None else '-'} | {h['n']} |")
    L += ["", "| run | LID acc | TTS CER (all) | halluc non-empty | decimals lost | dec loop | dec cap | dec empty |", "|---|---|---|---|---|---|---|---|"]
    g = lambda r, s, k: ((r.get("torture_" + s) or {}).get(k) or {}).get("rate")
    for t, r in R.items():
        L.append(f"| {t} | {r.get('heldout_lid_acc')} | {((r.get('tts_cer') or {}).get('all') or {}).get('cer_rom')} | {g(r,'halluc','nonempty')} | {g(r,'tts','decimal_lost')} | {g(r,'dec','loop')} | {g(r,'dec','cap')} | {g(r,'dec','empty')} |")
    open(a.md, "w").write("\n".join(L) + "\n"); print("\n".join(L))
