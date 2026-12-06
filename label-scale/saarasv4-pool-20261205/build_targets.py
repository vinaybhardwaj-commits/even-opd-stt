"""saarasv4-pool-20261205: build target list. v3-only + no-text consults (cut clips), minus held-out uids/patients.
Outputs targets_clean.tsv, targets_unknown.tsv, build_report.json. Read-only on everything outside this dir."""
import sys, os, json, csv, glob, hashlib, collections
sys.dont_write_bytecode = True
H = os.path.expanduser("~")
W = H + "/oc/fable/saarasv4-pool-20261205/"
sys.path.insert(0, H + "/dev/eta-lab-run/kit"); sys.path.insert(0, H + "/dev/eta-lab/studies/2026-09-24-surgery-30")
from reb import sarvam_lane as sl
import mb
def tsv(p): return list(csv.DictReader(open(p, newline=""), delimiter="\t"))
F = H + "/oc/fable/"
NV2 = F + "nextevent-v2-20261205/"; NV1 = F + "nextevent-20261205/"; LAB = F + "labelrun-v2-20261205/"
ho_rows = tsv(NV2 + "heldout600.tsv"); held_u = {r["consult_uid"] for r in ho_rows}
held_p = {r["patient_key"] for r in ho_rows}
for p in (NV2 + "heldout_patients600.txt", NV1 + "heldout_patients.txt"):
    held_p |= {l.strip() for l in open(p) if l.strip()}
assert len(held_u) == 600, len(held_u)
# patient evidence: existing maps (read-only), then Metabase for the rest
pm = collections.defaultdict(set)
for u, k in json.load(open(LAB + "patient_map.json")).items(): pm[u].add(k)
for r in json.load(open(NV2 + "pool_v2.json")) + json.load(open(NV2 + "heldout_full.json")): pm[r["consult_uid"]].add(r["patient_key"])
for u, ks in json.load(open(F + "sttft-v3-20261205/data/pm_all.json")).items(): pm[u] |= set(ks)
test_p = {r["patient_key"] for r in tsv(LAB + "split.tsv") if r["split"] == "test"}
# text indexes
def nwords(t): return sum(len((s.get("text") or "").split()) for s in t.get("segments") or [])
v4 = set(); v3 = set()
for p in glob.glob(H + "/eta-data/reb/*/*/_consults/*/tracks/stt.sarvam-saaras-v4__*.json"):
    u = p.split("/_consults/")[1].split("/")[0]
    try: t = json.load(open(p))
    except Exception: continue
    if t.get("status") == "ok" and nwords(t) > 0: v4.add(u)
for p in glob.glob(H + "/eta-data/reb/*/*/_consults/*/tracks/stt.sarvam-saaras-v3__*.json"):
    u = p.split("/_consults/")[1].split("/")[0]
    try: t = json.load(open(p))
    except Exception: continue
    if t.get("status") == "ok" and nwords(t) > 0: v3.add(u)
fm = {}
for r in tsv(F + "saarasfill-20261205/manifest.tsv"): fm[r["consult_uid"]] = r["status"]
for u, s in fm.items():
    f = F + "saarasfill-20261205/tx/%s.json" % u
    if s == "ok" and os.path.exists(f):
        try:
            if nwords(json.load(open(f))) > 0: v4.add(u)
        except Exception: pass
rows = sl.latest_rows()
cut = {u: r for u, r in rows.items() if r.get("status") == "cut"}
rep = collections.Counter()
cand = []
for u, r in cut.items():
    if u in v4: continue
    if fm.get(u) in ("empty", "too_long"): rep["skip_fill_" + fm[u]] += 1; continue
    cls = "v3only" if u in v3 else "notext"
    cand.append((u, cls, r))
rep["v3_ok_not_cut_clip"] = sum(1 for u in v3 if u not in v4 and u not in cut)
rep["candidates_v3only"] = sum(1 for c in cand if c[1] == "v3only"); rep["candidates_notext"] = sum(1 for c in cand if c[1] == "notext")
# Metabase for consults without patient evidence
need = [u for u, _, _ in cand if u not in pm]
rep["metabase_lookups"] = len(need)
for i in range(0, len(need), 300):
    ch = need[i:i + 300]; IN = ",".join("'%s'" % x for x in ch)
    c, rr, tr = mb.query('select consult_uid,_parent_id from "individuals-prescriptions" where consult_uid in (%s) and _parent_id is not null' % IN)
    assert not tr, "metabase truncated"
    for cu, p in rr: pm[cu].add(hashlib.sha256(p.encode()).hexdigest()[:12])
def minutes(r): return (sl._ist_ms(r["span_end"]) - sl._ist_ms(r["span_start"])) / 60000.0
clean = []; unknown = []
for u, cls, r in cand:
    ps = pm.get(u, set()); m = minutes(r)
    if u in held_u: rep["excluded_heldout_uid"] += 1; continue
    if ps & held_p: rep["excluded_heldout_patient"] += 1; continue
    row = (u, cls, "%.2f" % m, r["path"], ",".join(sorted(ps)), "1" if ps & test_p else "0")
    (clean if ps else unknown).append(row)
hdr = "consult_uid\tclass\taudio_min\tclip_path\tpatient_keys\ttest_split_patient\n"
for name, L in (("targets_clean.tsv", clean), ("targets_unknown.tsv", unknown)):
    with open(W + name, "w") as f:
        f.write(hdr); [f.write("\t".join(x) + "\n") for x in L]
# assertions in code
tc = {x[0] for x in clean} | {x[0] for x in unknown}
assert not (tc & held_u), "HELD-OUT UID IN TARGETS"
assert not any(set(x[4].split(",")) & held_p for x in clean if x[4]), "HELD-OUT PATIENT IN TARGETS"
assert not any(pm.get(u, set()) & held_p for u in tc), "HELD-OUT PATIENT (pm) IN TARGETS"
def stat(L):
    c = collections.Counter(x[1] for x in L); m = collections.defaultdict(float)
    for x in L: m[x[1]] += float(x[2])
    return {"n": len(L), "by_class": dict(c), "minutes": round(sum(m.values()), 1), "minutes_by_class": {k: round(v, 1) for k, v in m.items()},
            "over_7000s": sum(1 for x in L if float(x[2]) * 60 > 7000), "test_split_patient": sum(1 for x in L if x[5] == "1")}
rep = dict(rep); rep["clean"] = stat(clean); rep["unknown"] = stat(unknown)
tot = sum(float(x[2]) for x in clean + unknown)
rep["est_total_min"] = round(tot, 1); rep["est_inr"] = round(sum(max(float(x[2]) * 60, 30) * 0.49 / 60 for x in clean + unknown), 0)
rep["heldout_uids"] = len(held_u); rep["heldout_patients"] = len(held_p); rep["assert"] = "ok"
json.dump(rep, open(W + "build_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))
