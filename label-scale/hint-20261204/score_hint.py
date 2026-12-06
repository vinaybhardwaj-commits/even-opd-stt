"""Score every arm on the 52 usable consults (+ the extras, reported separately). Writes results.json. Metrics:
 recall = sum(found)/sum(entities), scorer v2 (found = any alias of a Gemini-heard drug entity in the transcript; alias = own tokens + brand AND generic tokens of the Rx med it maps to; true Rx used for aliasing in every arm).
 insertions = hint tokens present in the transcript (scorer matcher) but not supported by the reference.
 Bootstrap: consult resampling, 2000 draws, seed 7."""
import hl, json, os, sys
from hl import *
import numpy as np
import scorelib as S
WORK = hl.WORK; PRIMARY = "3.0"; SWEEP = ["1.5", "3.0", "5.0", "8.0"]
CONS = {}
def read_txt(p): return open(p).read() if os.path.exists(p) else None
def sarvam_text(p):
    if not os.path.exists(p): return None
    return json.load(open(p))["text"]
def arm_words(arm, u):
    if arm.startswith("SPAM"):        # no-audio ceiling: baseline words + every hint token appended
        c = CONS[u]; return arm_words("A", u) + list(c["hint_true"] if arm == "SPAM_true" else c["hint_ctl"])
    if arm == "A": return [w["s"] for w in load_cm_words(u)]
    if arm.startswith("E"):
        t = sarvam_text(f"{WORK}/sarvam/{arm}/{u}.json")
    else:
        t = read_txt(f"{WORK}/out/{arm}/{u}.txt")
    return None if t is None else S.words_from_text(t)
def hints_for(arm, c):
    return c["hint_ctl"] if (arm.startswith("D") or arm in ("E_ctl", "SPAM_ctl")) else c["hint_true"]
def evaluate(cons, meds_of, arms):
    per = {a: [] for a in arms}; ok = {}
    for a in arms:
        miss = [c["uid"] for c in cons if arm_words(a, c["uid"]) is None]
        ok[a] = not miss
        if miss: per[a] = None; continue
        for c in cons:
            u = c["uid"]; ws = arm_words(a, u); ents = unique_entities(u); meds = meds_of(c)
            f, n = S.recall_counts(ents, meds, ws); ins, unsupp, which = S.insertion_stats(hints_for(a, c), ents, meds, ws)
            ins_true, _ = S.insertions(c["hint_true"], ents, meds, ws)
            per[a].append({"uid": u, "lang": c["lang"], "found": f, "n": n, "ins": ins, "unsupp": unsupp, "ins_true_list": ins_true, "words": len(ws)})
    return per
def recall(rows, lang=None):
    rs = [r for r in rows if lang is None or r["lang"] == lang]; n = sum(r["n"] for r in rs)
    return (sum(r["found"] for r in rs) / n) if n else None
def cmp(per, a, b, key="found"):
    if per.get(a) is None or per.get(b) is None: return None
    na = [r[key] for r in per[a]]; nb = [r[key] for r in per[b]]; den = [r["n"] for r in per[a]]
    return S.paired_boot(na, nb, den)
def cmp_ins(per, a, b):
    if per.get(a) is None or per.get(b) is None: return None
    return S.mean_boot([r["ins"] for r in per[a]], [r["ins"] for r in per[b]])
def summarize(per, pairs):
    out = {"arms": {}, "diffs": {}, "ins_diffs": {}}
    for a, rows in per.items():
        if rows is None: out["arms"][a] = None; continue
        out["arms"][a] = {"recall": recall(rows), "found": sum(r["found"] for r in rows), "entities": sum(r["n"] for r in rows),
                          "recall_by_lang": {lg: recall(rows, lg) for lg in ("kn", "hi", "te")}, "ins_per_consult": float(np.mean([r["ins"] for r in rows])),
                          "ins_total": sum(r["ins"] for r in rows), "unsupported_hint_tokens": sum(r["unsupp"] for r in rows), "ins_rate_given_unsupported": (sum(r["ins"] for r in rows) / sum(r["unsupp"] for r in rows)) if sum(r["unsupp"] for r in rows) else None, "ins_true_list_per_consult": float(np.mean([r["ins_true_list"] for r in rows])), "words_per_consult": float(np.mean([r["words"] for r in rows]))}
    for a, b in pairs:
        out["diffs"][f"{a} - {b}"] = cmp(per, a, b)
        out["ins_diffs"][f"{a} - {b}"] = cmp_ins(per, a, b)
    return out
def main():
    cons = json.load(open(WORK + "/consults.json")); CONS.update({c["uid"]: c for c in cons}); rx = {c["uid"]: load_rx(c["uid"]) for c in cons}
    arms = ["A", "B", "B0"] + [f"{x}_{b}" for b in SWEEP for x in "CD"] + ["E0", "E_true", "E_ctl", "SPAM_true", "SPAM_ctl"]
    per = evaluate(cons, lambda c: rx[c["uid"]]["meds"], arms)
    P = PRIMARY
    pairs = [(f"C_{P}", f"D_{P}"), (f"C_{P}", "A"), (f"C_{P}", "B"), (f"C_{P}", "B0"), (f"D_{P}", "B0"), ("B0", "B"), ("E_true", "E_ctl"), ("E_true", "A"), ("E_true", "E0"), ("E_ctl", "E0"), ("E0", "A"), ("SPAM_true", "A"), ("E_true", "SPAM_true"), (f"C_{P}", "SPAM_true"), ("SPAM_ctl", "A")]
    pairs += [(f"C_{b}", f"D_{b}") for b in SWEEP if b != P] + [(f"C_{b}", "A") for b in SWEEP if b != P]
    res = {"n_consults": len(cons), "primary_boost": P, "main": summarize(per, pairs), "per_consult": per}
    cp = res["main"]["diffs"][f"C_{P} - D_{P}"]; ca = res["main"]["diffs"][f"C_{P} - A"]
    rc = res["main"]["arms"][f"C_{P}"]["recall"] if res["main"]["arms"][f"C_{P}"] else None; ra = res["main"]["arms"]["A"]["recall"]
    ci_ = res["main"]["diffs"][f"C_{P} - A"]; cins = res["main"]["arms"][f"C_{P}"]["ins_per_consult"] if res["main"]["arms"][f"C_{P}"] else None
    g1 = bool(ca and ca["ci95"][0] > 0); g2 = bool(cp and cp["ci95"][0] > 0); g3 = bool(cins is not None and cins <= 0.2)
    res["gate"] = {"C-A lower CI > 0": g1, "C-D lower CI > 0": g2, "C false insertions/consult <= 0.2": g3, "C ins/consult": cins, "PASS": g1 and g2 and g3}
    # extras (brand names from plan_of_management free text), reported separately
    if os.path.exists(WORK + "/extras.json") and os.path.exists(WORK + "/consults_extra.json"):
        ex = json.load(open(WORK + "/consults_extra.json"))
        if ex:
            CONS.update({c["uid"]: c for c in ex}); perx = evaluate(ex, lambda c: [{"tokens": [b] + [g for g in c["hint_true"] if g not in c["brands"]]} for b in c["brands"]], ["A", "B", "B0", f"C_{P}"])
            res["extras"] = {"n_consults": len(ex), "summary": summarize(perx, [(f"C_{P}", "A"), (f"C_{P}", "B0")])}
    json.dump(res, open(WORK + "/results.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("gate",)}, indent=1))
    for a, v in res["main"]["arms"].items(): print(a, None if v is None else (round(v["recall"], 4), v["found"], v["entities"], "ins/consult", round(v["ins_per_consult"], 3)))
    for k, v in res["main"]["diffs"].items(): print(k, v)
    for k, v in res["main"]["ins_diffs"].items(): print("ins", k, v)
if __name__ == "__main__": main()
