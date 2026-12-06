# Lane whisper-clin-build (Sonnet builder). Orchestrator: eta-stt-orch (fable, Cowork)

## Reporting
Report on ubus to `eta-stt-orch`:
- a short message at each milestone;
- a final report of 10 lines or fewer;
- any blocker immediately.

Name the model that served you. Large outputs go to files.

## Goal
Raise clinical-word recall of Even's English consult Whisper model, which is a fine-tune of whisper-large-v3-turbo.
- v0.1 is done: WER 19.4% against base 28.1%.
- Clinical recall is 54% against base 51% on 118 positives, which is within noise.

## Directory
Work in `~/oc/fable/whisperft-ctx-20261206/` (this lane's directory). A Lever A driver is already running here as PID 2971, decoding on t4's T4 under ~/gpu.lock. Do NOT kill or edit its running decode.

## Tasks

### 1. Write `scripts/score_ctx.py`
The Lever A driver runs it automatically once the file exists.
- Per variant, compute WER and clinical recall with consult-level bootstrap 95% CIs.
- Score clinical recall two ways:
  - the improved matcher `~/oc/fable/termmetrics-v2-20261206/tm2.py` (heard_as, generic, phonetic);
  - the old scorer used in `~/oc/fable/whisperft-20261206/scripts`.
- Also compute the decoy hallucination rate: decoy or negative terms of 5 or more characters, not on a stop-list, that appear in the transcript.
- Variants:
  - A0: fine-tuned, no prompt;
  - A1: fine-tuned, prompt = the patient's PRE-consult history terms;
  - A2: A1 plus the top EHRC terms;
  - A1 on the base model.
- Output `out/ctx_results.md` and `.json`.

### 2. Build Lever B, a clinical-weighted fine-tune
- Start from `~/oc/fable/whisperft-20261206/out/hf_best_fp16`.
- Oversample training windows that contain labelled clinical terms by 3×.
- Weight the loss 3× on tokens inside clinical-term spans, located by substring match of the corrected term in the target text.
- Run 1 epoch at LR 5e-6 with bf16 autocast and fp32 master weights. Dev is 5% of patients.
- Unit test: show that the weights land on the right tokens for 3 examples.
- Data and patterns: `~/oc/fable/whisperft-20261206/` (scripts/train.py, data/, drive.sh with ensure_vm_up, the watchdog with pidfile, the EXIT-trap stop, the heartbeat and the STOP path).

### 3. GPU for Lever B
- eta-ft-gpu4 is out of stock in asia-northeast1-a. Create `eta-ft-gpu7` (a2-highgpu-1g) with a zone sweep: asia-northeast1-b/c, asia-northeast3-a/b/c, asia-east1-a/b/c, us-central1-a/b/c/f, europe-west4-a/b. Fall back to a2-ultragpu-1g.
- Use the provisioning pattern from `~/oc/fable/sttft-v3-20261205/stages/s13_gpu_up.sh`.
- Auth: `. ~/oc/fable/gcp_env.sh`.
- Cap: INR 8,000. Stop the VM when done. Stop only, never delete.
- After training, decode the held-out English windows as A0 and A1 with the new model and score them with score_ctx.py.

## Rules
- Never train on held-out consults or patients (`~/oc/fable/nextevent-v2-20261205/heldout600.tsv`). Assert this.
- Never use the same consult's prescription in a prompt.
- Do not touch gpu5, gpu6, eta-medgemma-1, sttft-v3, unified-v04 or whisperft-20261206/out (read only).
- Never write inside ~/dev/eta-lab-run. No hard deletes. No patient names in reports or bus messages.
- Write `.bc/whisper-clin-build.done` when finished.
