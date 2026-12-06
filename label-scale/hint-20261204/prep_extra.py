import hl, json, os
from hl import *
rows = {r["consult_uid"]: r for r in study_rows()}; ex = json.load(open(hl.WORK + "/extras.json")); out = []
for u in sorted(ex):
    r = rows[u]; out.append({"uid": u, "lang": lang_of(r), "clip": os.path.expanduser("~/oc/stt-compare/phase2/audio/%s.mp3" % u), "dur_s": float(r["dur_s"]), "doctor": None,
                             "brands": ex[u]["brands"], "hint_true": ex[u]["hint_true"], "ctl_uid": None, "hint_ctl": []})
json.dump(out, open(hl.WORK + "/consults_extra.json", "w"), indent=1); print(len(out), [(o["lang"], o["dur_s"], o["hint_true"]) for o in out])
