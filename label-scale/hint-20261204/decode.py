"""Decode cached CTC log-probs: B (greedy), B0 (beam, no hints), C_<b> (true-patient hints), D_<b> (other-patient hints, same doctor). Writes out/<arm>/<uid>.txt.
PRIMARY boost (fixed before any scoring): 3.0 nats per hint token. Sweep (exploratory): 1.5, 5, 8."""
import hl, json, os, sys, time
from hl import *
import numpy as np
import hintlib as H
from multiprocessing import Pool
WORK = hl.WORK; PRIMARY = 3.0; SWEEP = [1.5, 3.0, 5.0, 8.0]
VOCAB = H.load_vocab()
def match(native, word): return tmatch(cmp_form(native), cmp_form(word))
def arms():
    a = ["B", "B0"]
    for b in SWEEP: a += [f"C_{b}", f"D_{b}"]
    return a
def do(args):
    c, arm = args; u = c["uid"]; outp = f"{WORK}/out/{arm}/{u}.txt"
    if os.path.exists(outp): return u, arm, "skip"
    z = np.load(f"{WORK}/ctc/{u}.npz"); n = len(z["starts"]); pieces = VOCAB[c["lang"]]; texts = []; trie = None; boost = 0.0; info = {}
    if arm[0] in "CD":
        boost = float(arm.split("_")[1]); hints = c["hint_true"] if arm[0] == "C" else c["hint_ctl"]
        trie, tot, cnt = H.build_trie(hints, c["lang"], pieces, match); info = {"variants_total": tot, "per_token": cnt}
    for k in range(n):
        lp = z[f"w{k}"].astype(np.float32)
        ids = H.greedy(lp) if arm == "B" else H.ctc_beam(lp, trie, boost)
        texts.append(H.ids_to_text(ids, pieces))
    os.makedirs(f"{WORK}/out/{arm}", exist_ok=True)
    open(outp + ".tmp", "w").write(" ".join(t for t in texts if t)); os.rename(outp + ".tmp", outp)
    if info: json.dump(info, open(f"{WORK}/out/{arm}/{u}.info.json", "w"))
    return u, arm, "ok"
if __name__ == "__main__":
    cons = json.load(open(WORK + "/" + os.environ.get("CONSULTS", "consults.json"))); only = set(sys.argv[2:]) if len(sys.argv) > 2 else None
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(c, a) for c in cons if os.path.exists(f"{WORK}/ctc/{c['uid']}.npz") for a in arms() if (not only or a in only)]
    with Pool(nproc) as p:
        for r in p.imap_unordered(do, jobs): print(*r, flush=True)
