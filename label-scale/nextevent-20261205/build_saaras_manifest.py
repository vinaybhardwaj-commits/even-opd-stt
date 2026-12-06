import csv, glob, json, os, collections
rs = list(csv.DictReader(open("heldout.tsv"), delimiter="\t"))
out = ["consult_uid\tpath\tmode\tmodel\tstatus\tlisted_in_heldout"]
n = 0; none = []
for r in rs:
    d = os.path.dirname(r["saaras_path"])
    rows = []
    for p in sorted(glob.glob(d + "/stt.sarvam-saaras-v4__saaras-v4__*.json")):
        try:
            t = json.load(open(p)); ex = t.get("extras", {})
            mode = ex.get("mode") or t.get("config", {}).get("job_parameters", {}).get("mode") or "?"
            rows.append((p, mode, t.get("model", "saaras:v4"), t.get("status", "?"), "1" if p == r["saaras_path"] else "0"))
        except Exception as e:
            rows.append((p, "unreadable", "", "error", "0"))
    if not rows: none.append(r["consult_uid"])
    for p, m, mo, st, l in rows:
        out.append(f"{r['consult_uid']}\t{p}\t{m}\t{mo}\t{st}\t{l}"); n += 1
open("saaras_tx_manifest.tsv", "w").write("\n".join(out) + "\n")
print("rows", n, "consults_without_track", len(none))
print(collections.Counter((x.split("\t")[2], x.split("\t")[4]) for x in out[1:]))
