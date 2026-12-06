#!/usr/bin/env python3
"""Generate tools/weights_list.tsv from what exists on t4 (re-run to refresh). Columns:
version <TAB> local_path <TAB> r2_key (relative to stt-models/<version>/) <TAB> note
Public base models: local_path = 'public: <source>', r2_key = '-'."""
import os, glob, sys
F = os.path.expanduser("~/oc/fable/")
rows = []
def add(v, p, key=None, note=""):
    rows.append((v, p if p.startswith("public:") else "~/oc/fable/" + p, key or ("-" if p.startswith("public:") else os.path.basename(p)), note))
def hfdir(v, d, prefix, note=""):
    for f in sorted(glob.glob(F + d + "/*")):
        if os.path.isfile(f) and not f.endswith(("state.json",)):
            add(v, d + "/" + os.path.basename(f), prefix + "/" + os.path.basename(f), note)
# v0.1
add("v0.1", "public: ai4bharat/indic-conformer-600m-multilingual (HF, MIT)", note="base model")
add("v0.1", "sttft-v2-20261205/out/pkg/indicconformer600m_consult_ft_v1.nemo", note="NeMo-layout package, CTC fine-tune")
add("v0.1", "sttft-v2-20261205/out/pkg/onnx_dropin/encoder.onnx", "onnx_dropin/encoder.onnx")
add("v0.1", "sttft-v2-20261205/out/pkg/onnx_dropin/ctc_decoder.onnx", "onnx_dropin/ctc_decoder.onnx")
add("v0.1", "sttft-v2-20261205/out/best.pt", note="raw training checkpoint of the package above")
# v0.2 (evacuated from eta-ft-gpu5)
G5 = "gcp-evac-20261206/eta-ft-gpu5/sttft-v3-20261205/work/"
add("v0.2", G5 + "winner.pt", note="stage A CTC winner = lr3e-4 run (encoder + CTC head)")
add("v0.2", G5 + "rnnt_best.pt", note="stage B RNNT heads on frozen winner encoder")
add("v0.2", G5 + "lr1e-4/ckpt/best_ok.pt", "sweep/lr1e-4_best_ok.pt", "sweep candidate")
# lr3e-4 best_ok.pt is byte-identical to winner.pt (same sha256), so it is not listed twice
# v0.4 (evacuated from eta-ft-gpu6): Whisper large-v3 side of the unified track
add("v0.4", "public: openai/whisper-large-v3 (HF, Apache-2.0)", note="Whisper base of the unified track")
G6 = "gcp-evac-20261206/eta-ft-gpu6/unified-v04-20261206/work/whisper/"
hfdir("v0.4", G6 + "best", "whisper/best", "Whisper fine-tune, best step")
hfdir("v0.4", G6 + "final", "whisper/final", "Whisper fine-tune, final step")
# Whisper EN v0.1
add("whisper-en-v0.1", "public: openai/whisper-large-v3-turbo (HF, MIT)", note="base model")
hfdir("whisper-en-v0.1", "whisperft-20261206/out/pkg/hf", "hf", "HF fp16 package")
add("whisper-en-v0.1", "whisperft-20261206/out/pkg/ggml-whisper-large-v3-turbo-consult-en-v01-f16.bin", "ggml/ggml-whisper-large-v3-turbo-consult-en-v01-f16.bin")
add("whisper-en-v0.1", "whisperft-20261206/out/pkg/ggml-whisper-large-v3-turbo-consult-en-v01-q5_0.bin", "ggml/ggml-whisper-large-v3-turbo-consult-en-v01-q5_0.bin")
add("whisper-en-v0.1", "whisperft-20261206/out/ckpt/best.pt", "ckpt/best.pt", "raw fp32 checkpoint")
add("whisper-en-v0.1", "whisperft-20261206/out/ckpt/final.pt", "ckpt/final.pt", "raw fp32 checkpoint")
# Whisper clinical Lever B (Lever A is prompt-only, no weights)
add("whisper-clin-lever-b", "public: openai/whisper-large-v3-turbo (HF, MIT)", note="base model")
hfdir("whisper-clin-lever-b", "whisperft-ctx-20261206/out/lever_b/model_best_fp16", "hf", "Lever B best, HF fp16")
w = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights_list.tsv"), "w")
w.write("# version\tlocal_path\tr2_key (under stt-models/<version>/)\tnote\n")
for r in rows:
    if not r[1].startswith("public:") and not os.path.exists(os.path.expanduser(r[1])):
        print("MISSING", r[1], file=sys.stderr)
    w.write("\t".join(r) + "\n")
print(len(rows), "rows")
