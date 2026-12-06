#!/usr/bin/env python3
"""Agreement filter: drop windows whose Saaras teacher text disagrees with the BASE Whisper turbo decode (WER). usage: make_final.py
Reads data/cand_{train,dev}.jsonl + work/base_decode_{train,dev}.jsonl, writes data/{train,dev}_final.jsonl and data/final_report.json."""
import os, sys, json, collections
sys.dont_write_bytecode = True
import jiwer
from transformers import WhisperTokenizer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo"); norm = EnglishTextNormalizer(tok.english_spelling_normalizer)
rep = {}
for sp in ("train", "dev"):
    hyp = {}
    for l in open("work/base_decode_%s.jsonl" % sp):
        o = json.loads(l); hyp[o["id"]] = o["hyp"]
    keep = []; c = collections.Counter(); hrs = 0.0; allh = 0.0
    for l in open("data/cand_%s.jsonl" % sp):
        r = json.loads(l)
        if r["id"] not in hyp: c["no_decode_or_audio"] += 1; continue
        ref = norm(r["text"]).strip(); hy = norm(hyp[r["id"]]).strip()
        allh += r["dur"]
        if not ref: c["empty_ref"] += 1; continue
        w = jiwer.wer(ref, hy) if hy else 1.0
        r["base_wer"] = round(w, 3)
        mixed = r["en_frac"] < 0.85; haslab = any(a.get("key") for a in r["labs"])
        thr = 0.8 if sp == "dev" else (0.9 if haslab else (0.35 if mixed else 0.6))
        if not hy and len(ref.split()) >= 6: c["drop_empty_hyp"] += 1; continue
        if w > thr: c["drop_wer_%s" % ("mixed" if mixed else "dominant")] += 1; continue
        keep.append(r); hrs += r["dur"]; c["kept"] += 1
    with open("data/%s_final.jsonl" % sp, "w") as f:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep[sp] = {"windows_in": sum(c.values()), "windows_kept": len(keep), "hours_in": round(allh / 3600, 2), "hours_kept": round(hrs / 3600, 2), "dropped": {k: v for k, v in c.items() if k != "kept"},
               "consults": len({r["uid"] for r in keep}), "patients": len({r["patient_key"] for r in keep}), "windows_with_clinical_labels": sum(1 for r in keep if any(a.get("key") for a in r["labs"]))}
json.dump(rep, open("data/final_report.json", "w"), indent=1); print(json.dumps(rep, indent=1)); print("MAKE_FINAL_DONE")
