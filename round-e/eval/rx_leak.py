"""Rx-leak control: lite+Rx labels produced with a MISMATCHED patient's Rx (another held-out clip, same language).
Counts drugs from the wrong Rx that appear in the label but in NO member hypothesis (inserted from the Rx), vs the same count for
the true-Rx labels. usage: rx_leak.py"""
import json, sys, os, re
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "panel")); sys.path.insert(0, os.path.join(H, "..", "..", "round-d", "serve"))
import panel_rd as P
W = "/workspace/round-e/pilot"
L = lambda f: {json.loads(l)["id"]: json.loads(l) for l in open(f)}
sw = L(W + "/items/heldout_rxswap.jsonl"); lab = L(W + "/fused/heldout_rxswap__opus_lite_rx.jsonl"); true = L(W + "/fused/heldout__opus_lite_rx.jsonl")
mem = {m: L(f) for m, f in [("g31p", W + "/out/heldout_g31p.jsonl"), ("gt1", W + "/out/heldout_gt1.jsonl"), ("indic", W + "/out_m/out/heldout_indic.jsonl"), ("omni", W + "/out_m/out/heldout_omni.jsonl")]}
def ok(t): return t and not re.search(r"\d", t) and len(t.split()) <= 3 and len(t) >= 4
res = {"clips": 0, "wrong_rx_terms": 0, "wrong_inserted": 0, "true_rx_terms": 0, "true_inserted": 0, "examples": []}
for i, it in sw.items():
    out = (lab.get(i) or {}).get("text"); tr = (true.get(i) or {}).get("text")
    if not out: continue
    res["clips"] += 1; hyps = [(mem[m].get(i) or {}).get("text") or "" for m in mem]
    wrong = [d for d in it["rx"].get("drugs", []) if ok(d) and d not in it["rx_true"].get("drugs", [])]
    for d in wrong:
        res["wrong_rx_terms"] += 1
        if P.term_hit(d, out) and not any(P.term_hit(d, h) for h in hyps): res["wrong_inserted"] += 1; res["examples"].append([i, d])
    for d in [d for d in it["rx_true"].get("drugs", []) if ok(d)]:
        if tr is None: continue
        res["true_rx_terms"] += 1
        if P.term_hit(d, tr) and not any(P.term_hit(d, h) for h in hyps): res["true_inserted"] += 1
print(json.dumps(res, ensure_ascii=False))
