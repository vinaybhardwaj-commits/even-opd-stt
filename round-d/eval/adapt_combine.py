"""Language-adaptive window policy (same rule for every model): per item, take the 15 s-window decode if the item's detected language
(majority of segment languages in ONE fixed LID run, --lid, default v06C1_auto_w30, identical for all models) is kn or te, else the 30 s decode. Writes a synthetic eval dir <out>.
usage: adapt_combine.py --evals private/evals --w30 X_auto_w30 --w15 X_auto_w15 --out X_adapt"""
import argparse, json, os, glob, collections
ap = argparse.ArgumentParser(); [ap.add_argument("--" + k) for k in ("evals", "w30", "w15", "out", "lid")]; a = ap.parse_args()
os.makedirs(f"{a.evals}/{a.out}", exist_ok=True); st = collections.Counter()
for f in glob.glob(f"{a.evals}/{a.w30}/*__*.jsonl"):
    b = os.path.basename(f); LID = {}
    for l in open(f"{a.evals}/{a.lid or 'v06C1_auto_w30'}/{b}"):
        q = json.loads(l); c = collections.Counter(s.get("lang") for s in q.get("segs") or [] if s.get("lang")); LID[q["id"]] = c.most_common(1)[0][0] if c else None
    R15 = {json.loads(l)["id"]: l for l in open(f"{a.evals}/{a.w15}/{b}")}
    with open(f"{a.evals}/{a.out}/{b}", "w") as o:
        for l in open(f):
            r = json.loads(l); L = LID.get(r["id"])
            if L in ("kn", "te") and r["id"] in R15: o.write(R15[r["id"]]); st[b.split("__")[0] + ":w15"] += 1
            else: o.write(l); st[b.split("__")[0] + ":w30"] += 1
open(f"{a.evals}/{a.out}/.done", "w").close(); print(json.dumps(st))
