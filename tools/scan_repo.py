#!/usr/bin/env python3
"""PHI / host / size scan of the repo working tree. Usage: python3 tools/scan_repo.py [repo_root] [report.md]
Flags: 10-digit Indian mobiles, emails, IPv4 (non-loopback), UHID style ids, IP-<digits> ids, uuid-like ids,
gs:// paths deeper than the bucket, files > 1 MB. Exit 1 if any hit."""
import os, re, sys
root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
report = sys.argv[2] if len(sys.argv) > 2 else None
PAT = {
 "mobile10": re.compile(r"(?<![\w.])(?:\+?91[- ]?)?[6-9]\d{9}(?![\w])"),
 "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
 "ipv4": re.compile(r"(?<![\d.])(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)"),
 "uhid": re.compile(r"UHI" + r"D-|\bIP-\d+"),
 "uuid": re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
 "gs_deep": re.compile(r"gs://[A-Za-z0-9._-]+/[^\s'\"`)\]>]+"),
}
hits, expl, big, nfiles, total = [], [], [], 0, 0
OKBUCKET = re.compile(r"gs://clinical-infra-eta-(models|labels)/[A-Za-z0-9._-]+/?[.,;]?$|gs://\.\.\./")  # artifact destination prefixes, no object/id segment
for d, ds, fs in os.walk(root):
    ds[:] = [x for x in ds if x != ".git"]
    for f in fs:
        p = os.path.join(d, f); rel = os.path.relpath(p, root); nfiles += 1; sz = os.path.getsize(p); total += sz
        if sz > 1024 * 1024: big.append((rel, sz))
        try: txt = open(p, errors="replace").read()
        except Exception: continue
        for i, line in enumerate(txt.splitlines(), 1):
            for k, rx in PAT.items():
                for m in rx.finditer(line):
                    (expl if k == "gs_deep" and OKBUCKET.match(m.group(0)) else hits).append((k, rel, i, m.group(0)[:80], line.strip()[:140]))
out = ["# scan_repo.py report", "", "files: %d, total bytes: %d" % (nfiles, total), "files > 1 MB: %d" % len(big)]
out += ["- %s (%d bytes)" % b for b in big]
out += ["", "explained gs:// destination prefixes (model/label bucket folders, not object paths, no ids): %d" % len(expl)]
out += ["- %s:%d `%s`" % (r, i, m) for k, r, i, m, c in expl]
out += ["", "hits: %d" % len(hits), "", "| rule | file:line | match | context |", "|---|---|---|---|"]
out += ["| %s | %s:%d | `%s` | `%s` |" % (k, r, i, m.replace("|", "/"), c.replace("|", "/").replace("`", "'")) for k, r, i, m, c in hits]
txt = "\n".join(out) + "\n"
if report: open(report, "w").write(txt)
print(txt if len(txt) < 6000 else txt[:6000] + "\n...(truncated; see report)")
sys.exit(1 if (hits or big) else 0)
