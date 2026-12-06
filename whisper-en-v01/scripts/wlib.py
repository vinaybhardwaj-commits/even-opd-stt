"""Shared helpers for the whisper-large-v3-turbo consult-English fine-tune (whisperft-20261206)."""
import os, sys, json, csv, re, glob, hashlib, collections, unicodedata

OF = os.path.expanduser("~/oc/fable/")
H = os.path.expanduser("~/oc/fable/whisperft-20261206/")
NV1 = OF + "nextevent-20261205/"
NV2 = OF + "nextevent-v2-20261205/"
LAB2 = OF + "labelrun-v2-20261205/"
LAB3 = OF + "sttft-v3-20261205/labels_v3/"
LABEN = H + "labelfix/"
HOLAB = OF + "heldout-labels-20261205/"
FILL = OF + "saarasfill-20261205/"
POOL = OF + "saarasv4-pool-20261205/"
CLIPS = os.path.expanduser("~/eta-data/consult/clips/")


def tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def jl(path):
    with open(path) as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def heldout_uids():
    return {r["consult_uid"] for r in tsv(NV2 + "heldout600.tsv")}


def heldout_patients():
    s = set()
    for p in (NV2 + "heldout_patients600.txt", NV1 + "heldout_patients.txt"):
        s |= {l.strip() for l in open(p) if l.strip()}
    s |= {r["patient_key"] for r in tsv(NV2 + "heldout600.tsv")}
    for p in (NV1 + "heldout_full.json", NV2 + "heldout_full.json"):
        try:
            for r in json.load(open(p)):
                if r.get("patient_key"):
                    s.add(r["patient_key"])
        except Exception:
            pass
    return s


def patient_map():
    """uid -> patient_key, union of every map on t4 (consults with unknown patient are excluded from training)."""
    pm = {}
    def add(u, k):
        if u and k:
            pm.setdefault(u, k)
    for p in (LAB2 + "patient_map.json", LAB3 + "patient_map.json"):
        try:
            for u, k in json.load(open(p)).items():
                add(u, k)
        except Exception:
            pass
    for p in (NV2 + "pool_v2.json", NV2 + "heldout_full.json", NV1 + "heldout_full.json", NV1 + "pool.json"):
        try:
            for r in json.load(open(p)):
                add(r.get("consult_uid"), r.get("patient_key"))
        except Exception:
            pass
    for p in (LAB2 + "consults.tsv", OF + "sttft-v3-20261205/labeler/consults.tsv", LABEN + "consults.tsv", HOLAB + "consults.tsv"):
        try:
            for r in tsv(p):
                add(r["consult_uid"], r.get("patient_key"))
        except Exception:
            pass
    for r in tsv(POOL + "targets_clean.tsv"):
        add(r["consult_uid"], (r.get("patient_keys") or "").split(",")[0].strip())
    for r in jl(OF + "sttft-v2-20261205/data/index.jsonl"):
        add(r["consult_uid"], r.get("patient_key"))
    for r in tsv(OF + "sttft-20261205/data/english_consults.tsv"):
        add(r["consult_uid"], r.get("patient_key"))
    for p in (LAB3 + "labels.jsonl", LAB2 + "labels.jsonl", HOLAB + "merged_labels.jsonl"):
        try:
            for r in jl(p):
                add(r["consult_uid"], r.get("patient_key"))
        except Exception:
            pass
    return pm


def lang2(x):
    return (x or "").split("-")[0].lower()


def load_track(path):
    """list of segments {t0,t1,text,lang,spk} sorted by t0 (all languages)."""
    t = json.load(open(path))
    out = []
    for s in t.get("segments", []):
        ex = s.get("extras") or {}
        t0, t1 = ex.get("clip_t0_s"), ex.get("clip_t1_s")
        txt = re.sub(r"\s+", " ", (s.get("text") or "")).strip()
        if t0 is None or t1 is None or not txt:
            continue
        out.append({"t0": float(t0), "t1": float(t1), "text": txt, "lang": lang2(s.get("lang")), "spk": s.get("speaker")})
    out.sort(key=lambda x: (x["t0"], x["t1"]))
    return out


def latin_frac(txt):
    al = [c for c in txt if c.isalpha()]
    if not al:
        return 0.0
    return sum(1 for c in al if c.isascii()) / len(al)


def is_en_seg(s):
    return s["lang"] == "en" and latin_frac(s["text"]) >= 0.97 and any(c.isalpha() for c in s["text"])


MAXW = 29.5      # speech span cap; the cut adds PAD each side -> <= 29.9 s
PAD = 0.2
MAXGAP = 2.0


def build_windows(segs):
    """Group consecutive English-tagged Saaras segments into <=29.5 s windows. A non-English segment always closes the
    current window; a window overlapped by a non-English segment (> 0.3 s) is flagged tainted."""
    wins = []
    cur = None
    for s in segs:
        if is_en_seg(s):
            if cur and s["t0"] - cur["t1"] <= MAXGAP and max(cur["t1"], s["t1"]) - cur["t0"] <= MAXW:
                cur["segs"].append(s)
                cur["t1"] = max(cur["t1"], s["t1"])
            else:
                if cur:
                    wins.append(cur)
                cur = {"t0": s["t0"], "t1": s["t1"], "segs": [s]}
        else:
            if cur:
                wins.append(cur)
                cur = None
    if cur:
        wins.append(cur)
    non = [s for s in segs if not is_en_seg(s)]
    for w in wins:
        ov = 0.0
        for s in non:
            if s["t1"] < w["t0"]:
                continue
            if s["t0"] > w["t1"]:
                break
            ov += max(0.0, min(s["t1"], w["t1"]) - max(s["t0"], w["t0"]))
        w["tainted"] = ov > 0.3
        w["dur"] = w["t1"] - w["t0"]
        w["text"] = " ".join(s["text"] for s in w["segs"])
        w["nwords"] = len(w["text"].split())
    return wins


def rel_segments(w, cut0):
    """per-segment relative timestamps for the timestamp-format target, monotone (overlaps clamped)."""
    out = []
    last = 0.0
    for s in w["segs"]:
        a = max(s["t0"] - cut0, last)
        b = max(s["t1"] - cut0, a + 0.04)
        out.append({"t0": round(a, 2), "t1": round(b, 2), "text": s["text"]})
        last = b
    return out


def norm_tok(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def clean_term(s):
    s = re.sub(r"\(.*?\)", " ", s or "")
    s = re.sub(r"[^A-Za-z0-9 +\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_dose(s):
    toks = s.split()
    while len(toks) > 1 and re.search(r"\d", toks[-1]):
        toks.pop()
    return " ".join(toks)
