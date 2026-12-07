"""unit test (CPU, tokenizer only) of train_v06.py prompted rows on 50 real rows: format == decode_consults_v06.py prompt, loss mask, unprompted rows == v05 semantics, wrong-doctor share, determinism."""
import sys, json, os
R = os.path.expanduser("~/oc/fable/v05-20261206/recipe/"); INIT = os.path.expanduser("~/oc/fable/whisperft-20261206/out/hf_best_fp16")   # tokenizer files only (same large-v3 vocabulary as the Volume init)
H = os.path.expanduser("~/oc/fable/v05-20261206/rxfix/work/context/hints_train.jsonl")
sys.argv = ["t", "--work", "/tmp/v06t", "--init", INIT, "--main", R + "manifests/full_prod_b2/main.jsonl", "--dev", R + "manifests/full_prod_b2/dev.jsonl", "--steps", "10", "--hints", H, "--prompt_frac", "0.5"]
src = open(R + "scripts/train_v06.py").read(); src = src[:src.index("M = load_model(a.init); LD = find_last()")]
g = {"__name__": "t"}; exec(compile(src, "train_v06_prefix", "exec"), g)
MAIN = g["MAIN"]; HM = g["HM"]; PRE = g["PRE"]; SOP = g["SOP"]; FT = g["FT"]
rows = [w for w in MAIN if w.get("uid") in HM][:400]; import random; random.Random(3).shuffle(rows); rows = rows[:50]
# decoder-side reference build (same logic as decode_consults_v06.py prompt_ids, using the WhisperProcessor tokenizer)
Pt = g["P"].tokenizer
def dec_prompt(u):
    r = HM[u]; tk = lambda t: Pt.encode(" " + t, add_special_tokens=False); dec_ = [d for d in r.get("decoys", []) if d]; hs = []; seen = set()
    for h in r["hints"]:
        if h not in seen: seen.add(h); hs.append(h)
    while hs and len(tk(", ".join(hs + dec_))) > 120: hs.pop()
    return [Pt.convert_tokens_to_ids("<|startofprev|>")] + tk(", ".join(hs + dec_))[:120]
nprom = nown = nwrong = 0; bad = []
for w in rows:
    ids, wt, hs, npre, kind = g["encode"](w); ids2, wt2, hs2, npre2, kind2 = g["encode"](w)
    assert (ids, wt, npre, kind) == (ids2, wt2, npre2, kind2), "not deterministic"
    nq = npre - len(PRE)
    if nq:
        nprom += 1; nown += kind == "own"; nwrong += kind == "wrong"
        q = ids[:nq]; assert q[0] == SOP and ids[nq:npre] == PRE and ids[-1] == g["EOS"]
        if kind == "own": assert q == dec_prompt(w["uid"]), "train prompt != decode prompt"
        assert nq - 1 <= 120 and len(ids) <= 444
    else: assert ids[:npre] == PRE
    assert len(wt) == len(ids) - npre
# collate mask check
import numpy as np
b = []
for w in rows:
    ids, wt, hs, npre, kind = g["encode"](w); b.append((np.zeros((2, 2), dtype="float32"), ids, wt, w["text"], hs, 0, npre, kind))
f, ids, y, W, t, hs, po, pw = g["coll"](b)
for i, x in enumerate(b):
    npre = x[6]; n = len(x[1])
    assert (y[i, :npre] == -100).all() and (y[i, npre:n] == ids[i, npre:n]).all(), "mask"
    lab = y[i, 1:]; assert (lab[:npre - 1] == -100).all() and lab[npre - 1] != -100          # first predicted token = first text token
    assert (W[i, :npre] == 0).all()
print("OK rows", len(rows), "prompted", nprom, "own", nown, "wrong", nwrong, "coll own/wrong", po, pw)
# prompt share and wrong share over 3000 main rows (deterministic hash draws)
pr = [g["pick_prompt"](w)[1] for w in MAIN[:3000] if w.get("uid") in HM]; import collections; print("share over", len(pr), collections.Counter(pr))
