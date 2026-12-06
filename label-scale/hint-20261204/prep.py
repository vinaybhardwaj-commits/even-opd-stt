import hl, json, os
from hl import *
rows = study_rows(); uids = [r["consult_uid"] for r in rows]
byu = {r["consult_uid"]: r for r in rows}
rx = {u: load_rx(u) for u in uids}
use = [u for u in uids if rx[u]["tokens"]]
def overlap(t, true_tokens):
    return any(tmatch(cmp_form(t), cmp_form(x)) for x in true_tokens)
out = []
for u in sorted(use):
    r = rx[u]; doc = r["doctor_uid"]
    # control: next consult (cyclic, sorted by uid) of the same doctor with a different patient; else any other consult (flag)
    cands = [v for v in sorted(use) if v != u and rx[v]["doctor_uid"] == doc and rx[v]["patient_uid"] != r["patient_uid"]]
    same_doc = bool(cands)
    if not cands: cands = [v for v in sorted(use) if v != u and rx[v]["patient_uid"] != r["patient_uid"]]
    # choose the candidate whose non-overlapping token count is closest to the true list size (ties: cyclic order after u)
    order = [v for v in cands if v > u] + [v for v in cands if v < u]
    def nov(v): return [t for t in rx[v]["tokens"] if not overlap(t, r["tokens"])]
    ctl = min(order, key=lambda v: (abs(len(nov(v)) - len(r["tokens"])) if nov(v) else 10**6, order.index(v)))
    same_doc = rx[ctl]["doctor_uid"] == doc
    ctl_tokens = nov(ctl)
    out.append({"uid": u, "lang": lang_of(byu[u]), "clip": os.path.expanduser("~/oc/stt-compare/phase2/audio/%s.mp3" % u), "dur_s": float(byu[u]["dur_s"]), "doctor": doc,
                "hint_true": r["tokens"], "ctl_uid": ctl, "ctl_same_doctor": same_doc, "hint_ctl": ctl_tokens})
json.dump(out, open(WORK + "/consults.json", "w"), indent=1)
print("usable", len(out), "same-doctor control", sum(o["ctl_same_doctor"] for o in out), "mean true/ctl tokens",
      sum(len(o["hint_true"]) for o in out) / len(out), sum(len(o["hint_ctl"]) for o in out) / len(out), "empty ctl", sum(not o["hint_ctl"] for o in out))
import collections; print(collections.Counter(o["lang"] for o in out), "total dur min", sum(o["dur_s"] for o in out) / 60)
