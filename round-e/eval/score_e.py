"""Round E pilot scorer: per set x language x system romanised CER/WER (Round D normaliser: numfmt + uroman + phonetic fold,
identical for reference and hypothesis), Rx drug recall where the Rx is known, and paired bootstrap 95% CI of (system - baseline)
CER by item. Reference = known text (synthetic + public human-transcribed sets) or a named panel output (Even audio).
usage: score_e.py --items I --systems a=F,b=G --ref text|FILE --baseline saaras4 --out R.json"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "panel"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "round-d", "serve"))
import panel_rd as P, re
# Fillers are dropped from reference AND hypothesis (Whisper-normaliser convention); public references omit them, verbatim panels keep them.
FILL = re.compile(r"(?<![\w])(uh+|um+|umm+|hmm+|hm+|mm+|ah+|aa+|er+|erm+|उह+|अं+|हम्म+|हूं|ಅ+ಂ|ಹ್ಮ್|ఆ+|ఉ+మ్|హ్మ్)(?![\w])", re.I)
def defill(t): return FILL.sub(" ", t or "") if t is not None else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", required=True); ap.add_argument("--systems", required=True)
    ap.add_argument("--ref", default="text"); ap.add_argument("--baseline", default="saaras4"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); its = P.rows(a.items)
    S = {k: {r["id"]: r for r in P.rows(v)} for k, v in (kv.split("=", 1) for kv in a.systems.split(",")) if os.path.exists(v)}
    REF = None if a.ref == "text" else {r["id"]: r for r in P.rows(a.ref)}
    per = {}   # sys -> id -> (ce, cn, we, wn, drug_hit, drug_n)
    for k, M in S.items():
        per[k] = {}
        for it in its:
            ref = it.get("text") if REF is None else (REF.get(it["id"]) or {}).get("text")
            h = (M.get(it["id"]) or {}).get("text")
            if ref is None or h is None: continue
            ce, cn, we, wn = P.rates(defill(ref), defill(h), True); dh = dn = 0
            for t in (it.get("rx") or {}).get("drugs", []):
                if P.term_hit(t, ref): dn += 1; dh += bool(P.term_hit(t, h))
            per[k][it["id"]] = (ce, cn, we, wn, dh, dn)
    langs = sorted({it["lang"] for it in its}) + ["all"]
    res = {"ref": a.ref, "baseline": a.baseline, "table": {}}
    for k in per:
        for L in langs:
            ids = [it["id"] for it in its if (L == "all" or it["lang"] == L) and it["id"] in per[k]]
            if a.baseline in per: ids = [i for i in ids if i in per[a.baseline]]
            if not ids: continue
            agg = [sum(per[k][i][j] for i in ids) for j in range(6)]
            row = {"n": len(ids), "cer": round(agg[0] / max(agg[1], 1), 4), "wer": round(agg[2] / max(agg[3], 1), 4),
                   "drug_recall": round(agg[4] / agg[5], 3) if agg[5] else None}
            if a.baseline in per and k != a.baseline:
                rnd = random.Random(1); d = []
                for _ in range(1000):
                    smp = [rnd.choice(ids) for _ in ids]
                    c1 = sum(per[k][i][0] for i in smp) / max(sum(per[k][i][1] for i in smp), 1)
                    c0 = sum(per[a.baseline][i][0] for i in smp) / max(sum(per[a.baseline][i][1] for i in smp), 1)
                    d.append(c1 - c0)
                d.sort(); b = sum(per[a.baseline][i][0] for i in ids) / max(sum(per[a.baseline][i][1] for i in ids), 1)
                row["d_vs_base"] = round(row["cer"] - b, 4); row["ci"] = [round(d[25], 4), round(d[974], 4)]
                row["verdict"] = "WIN" if d[974] < 0 else ("LOSS" if d[25] > 0 else "tie")
            res["table"].setdefault(k, {})[L] = row
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    sysl = list(res["table"]); print("system".ljust(18) + "".join(L.rjust(16) for L in langs))
    for k in sysl:
        print(k.ljust(18) + "".join((f"{res['table'][k][L]['cer']:.3f}" + ({"WIN": "+", "LOSS": "-", "tie": "="}.get(res['table'][k][L].get("verdict"), " ")) + f"({res['table'][k][L]['n']})").rjust(16) if L in res["table"][k] else "".rjust(16) for L in langs))

if __name__ == "__main__": main()
