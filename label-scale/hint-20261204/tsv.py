import json, os, csv
W = os.path.expanduser("~/oc/fable/hint-20261204"); R = json.load(open(W + "/results.json")); P = R["primary_boost"]
cons = {c["uid"]: c for c in json.load(open(W + "/consults.json"))}
arms = ["A", "B", "B0", f"C_{P}", f"D_{P}", "E0", "E_true", "E_ctl", "SPAM_true", "C_5.0", "D_5.0"]
per = R["per_consult"]; fn = W + "/per_consult.tsv"
fd = os.open(fn, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["uid", "lang", "n_heard_drug_entities", "n_hint_true", "n_hint_ctl", "ctl_same_doctor"] + [f"{a}_{k}" for a in arms for k in ("found", "ins")])
    for i, u in enumerate(cons):
        row = [u, cons[u]["lang"], per["A"][i]["n"], len(cons[u]["hint_true"]), len(cons[u]["hint_ctl"]), cons[u]["ctl_same_doctor"]]
        for a in arms:
            r = per[a][i] if per.get(a) else None
            assert r is None or r["uid"] == u
            row += [r["found"], r["ins"]] if r else ["", ""]
        w.writerow(row)
os.chmod(fn, 0o600)
print("rows", len(cons), "same-doctor controls", sum(c["ctl_same_doctor"] for c in cons.values()))
sp = sum(json.loads(l)["inr"] for l in open(W + "/spend.jsonl") if l.strip()); print("sarvam INR", round(sp, 1))
