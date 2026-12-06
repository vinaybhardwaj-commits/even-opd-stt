#!/usr/bin/env python3
"""Assemble out/pkg (ggml f16 [+ q5_0], HF fp16 dir, README, eval reports, SHA256SUMS)."""
import os, json, shutil, hashlib, collections
H = os.path.expanduser("~/oc/fable/whisperft-20261206/"); P = H + "out/pkg/"; os.makedirs(P, exist_ok=True)
NAME = "whisper-large-v3-turbo-consult-en-v01"
def J(p, d=None):
    try: return json.load(open(H + p))
    except Exception: return d
def link(src, dst):
    if os.path.exists(dst): os.remove(dst)
    try: os.link(src, dst)
    except Exception: shutil.copy(src, dst)
link(H + "out/ggml/ggml-model.bin", P + "ggml-whisper-large-v3-turbo-consult-en-v01-f16.bin")
if os.path.exists(H + "out/ggml/ggml-model-q5_0.bin") and os.path.getsize(H + "out/ggml/ggml-model-q5_0.bin") > 1e8:
    gc = J("out/ggml_check.json", {}).get("results", {}).get("q5_0")
    if gc and gc["mean"] < 0.3: link(H + "out/ggml/ggml-model-q5_0.bin", P + "ggml-whisper-large-v3-turbo-consult-en-v01-q5_0.bin")
if os.path.exists(P + "hf"): shutil.rmtree(P + "hf")
shutil.copytree(H + "out/hf_best_fp16", P + "hf")
for f in ("out/heldout_results.md", "out/heldout_results.json", "out/ggml_check.json", "data/build_report.json", "data/final_report.json", "data/heldout_eval_report.json", "out/run/evals.jsonl", "out/run/TRAIN_SUMMARY.json", "out/run/best.json", "out/run/train.log"):
    if os.path.exists(H + f): shutil.copy(H + f, P + os.path.basename(f))
fr = J("data/final_report.json", {}); br = J("data/build_report.json", {}); hr = J("out/heldout_results.json", {}); ts = J("out/run/TRAIN_SUMMARY.json", {}); gc = J("out/ggml_check.json", {})
ev = [json.loads(l) for l in open(H + "out/run/evals.jsonl")] if os.path.exists(H + "out/run/evals.jsonl") else []
sp = collections.defaultdict(float)
for fn in ("spend.jsonl",):
    for l in open(H + fn):
        o = json.loads(l); sp[o["what"]] += o["inr"]
L = []
L.append("# %s" % NAME); L.append("")
L.append("Full fine-tune of openai/whisper-large-v3-turbo on Even consult English speech (OPD consult recordings). Not deployed; ggml f16 is a drop-in for whisper.cpp (same layout as ggml-large-v3-turbo.bin).")
L.append("")
L.append("## Data"); L.append("")
for sp_ in ("train", "dev"):
    d = fr.get(sp_, {})
    L.append("- %s: %s windows, %s h, %s consults, %s patients (windows with a corrected clinical label: %s)" % (sp_, d.get("windows_kept"), d.get("hours_kept"), d.get("consults"), d.get("patients"), d.get("windows_with_clinical_labels")))
L.append("- Teacher text: Saaras v4 English-tagged segments, grouped into windows of at most 29.5 s. Clinical words corrected from Gemini-4 audio-confirmed labels (signed-prescription terms): replace only a near-phonetic misspelling of the term; keep the heard form when the speaker said a generic or description; drop a window whose spoken term is absent from the text.")
L.append("- Filter: windows whose Saaras text disagrees with the base model decode (WER above 0.6, 0.35 for mixed-language consults, 0.9 with a clinical label) are dropped. Training format: 50% with segment timestamps, 50% without.")
L.append("- Excluded: all 600 frozen held-out consults and every consult of a held-out patient (asserted in build_data.py and in train.py); pool consults with pool_set=unknown; consults with no patient mapping.")
L.append("- Build counters: %s" % json.dumps({k: v for k, v in br.items() if k.startswith(("lab_", "drop_", "excl_"))}))
L.append(""); L.append("## Training"); L.append("")
L.append("bf16 autocast, fp32 master weights, AdamW lr 1e-5, 10% warmup then linear decay, 3 epochs, effective batch 32. Evaluated every 10% of steps: dev WER (patient-disjoint), clinical-term dev recall, LibriSpeech test-clean (400 utts) WER with a guard of 1.10x base.")
L.append(""); L.append("| step | dev WER | clinical recall (n) | LibriSpeech WER | guard |"); L.append("|---|---|---|---|---|")
for e in ev: L.append("| %s | %s | %s (%s) | %s | %s |" % (e["step"], e.get("dev_wer"), e.get("clin_recall"), e.get("clin_n"), e.get("ls_wer"), e.get("guard_ok", "-")))
L.append(""); L.append("Best checkpoint: %s" % json.dumps(ts.get("best"))); L.append("")
L.append("## Held-out English windows (reference = Saaras v4 English text)"); L.append("")
if os.path.exists(H + "out/heldout_results.md"): L.append(open(H + "out/heldout_results.md").read())
L.append("Mini rows are the router transcripts (words assigned to windows by linear time interpolation inside coarse segments), so they carry an alignment penalty that base and fine-tuned window decodes do not.")
L.append(""); L.append("## ggml conversion check (whisper.cpp greedy vs HF greedy on 3 held-out windows)"); L.append(""); L.append("```"); L.append(json.dumps(gc.get("results", {}), indent=1)); L.append("```")
L.append(""); L.append("## Spend (INR, estimates)"); L.append(""); L.append("```"); L.append(json.dumps({k: round(v) for k, v in sp.items()})); L.append("```")
L.append(""); L.append("## Files"); L.append("")
L.append("- ggml-whisper-large-v3-turbo-consult-en-v01-f16.bin: whisper.cpp model. Mini install = copy over the large-v3-turbo model path (not done).")
L.append("- hf/: transformers fp16 weights, tokenizer, feature extractor (best checkpoint).")
L.append("- SHA256SUMS, evals.jsonl, heldout_results.*, build_report.json, final_report.json, train.log.")
open(P + "README.md", "w").write("\n".join(L) + "\n")
# SHA256SUMS over files
fs = []
for r, d, f in os.walk(P):
    for x in f:
        if x != "SHA256SUMS": fs.append(os.path.relpath(os.path.join(r, x), P))
with open(P + "SHA256SUMS", "w") as o:
    for x in sorted(fs):
        h = hashlib.sha256()
        with open(P + x, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
        o.write("%s  %s\n" % (h.hexdigest(), x))
print("FINALIZE_DONE", len(fs), "files")
