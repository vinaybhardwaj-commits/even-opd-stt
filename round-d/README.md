# Round D, phase 1 (successor to v0.6 C1)

Phase 1 covers decoder fixes, a frozen held-out set with an AI panel reference, and the Round D training data. **No training runs have been started.**
Saaras v4 stays in live Scribe. The gates here are evaluation-only. Nothing here is wired into Scribe or Even-Transcription-Assistant.
**There is no human transcription, correction or review anywhere in this pipeline.**
This repo holds no audio, no patient transcripts, no keys and no tokens. Secrets are referenced only by file path.

## A. Week-1 shadow decoder (`serve/`)
- `serve/server.py` is a drop-in for the Mini's tailnet-only v0.6 endpoint (`~/dev/even-opd-stt-v06/server/server.py`, LaunchAgent `com.even.opd-stt-v06`, port 8090). The old file is kept as `server.py.bak-pre-roundd`.
- Configs are selected per request with the form field `config=legacy|w1`. The default comes from env `STT_CONFIG` (w1).
  - `legacy`: v0.6 as before.
  - `w1`:
    - windows cut at the quietest 100 ms between 24 and 28 s
    - max_new 440
    - Silero VAD gate (`VAD_THR` 0.5, `VAD_MIN_SPEECH` 0.3 s)
    - no doctor-hint prompt
    - `numfmt` post-processor
    - per-window routing: an English window stays on v0.6. kn/te/hi windows, and any window that loops or hits the cap, go to Saaras v4 via the clinical-infra gateway.
  - Overrides: `route=0` (v0.6 only) and `vad=0`.
- `serve/numfmt.py` handles numbers, decimals, units and 1-0-1 schedules. Tests are in `tests/test_numfmt.py` (`pytest round-d/tests`).
- `serve/sarvam_client.py` calls Saaras through the gateway (GCP SA → STS → SigV4). It keeps a ledger with no transcript text and enforces an INR cap.
- To measure: `eval/w1_measure.py` runs on the Mini against the endpoint (passes `rd-mini-legacy`, `rd-w1-v06only`, `rd-w1`). `eval/w1_score.py` applies the stt-torture `score.py` logic.

## B. Frozen held-out set + AI panel (`data/select_heldout.py`, `panel/`)
- The set is 60 × 180 s clips from December 3–10 consults (training ended on Dec 2). No clip comes from a training consult uid.
  - Stratified by language (en 20, kn 16, hi 14, te 10 = 30 min of Telugu), doctor (≤3 per doctor, relaxed for Telugu) and room (≤6).
- It lives privately on the Mini at `~/dev/round-d/heldout/` (mode 700); `FROZEN.md5` lists the checksums. **Never train on it.**
- The reference transcript is the AI panel's adjudicated output:
  - `panel/panel.py` covers the Gemini member, the Saaras member, adjudication and scoring.
  - Gemini runs `gemini-transcribe-1` in VERBATIM mode, with no vocabulary and no drug list.
  - Saaras v4 runs through the gateway.
  - IndicConformer-600M runs as `panel/indic_modal.py` (Modal, CPU, RNNT, 8 s chunks; it has no English).
  - Claude Opus (Bedrock) adjudicates. Members are anonymised as System A/B/C, and the Rx is used only as spelling context.
- Calibration uses no humans:
  - (a) synthetic TTS/Rx clips with known text
  - (b) Rx-anchored drug-term recall
  - (c) inter-member agreement

## C. Training data (`data/`)
- `align_split_modal.py`: MMS_FA forced alignment plus Silero VAD on every row longer than 20 s. Rows are bounded by Saaras chunk timestamps (Modal, A10G).
- `build_round_d.py` builds D-a:
  - segments of 20 s or less as `ref:'slice'` parts, so the existing `train_v06.read()` loads them unchanged
  - 6% empty/filler rows
  - numfmt targets
  - Telugu-script check
  - te/kn ×1.5 via `#w2` duplicates
  - held-out uids excluded
- `v06_decode_modal.py`: the v0.6 cap-440 relabel decode, which is the input to D-b label fusion.
- `configs/round_d.yaml` and `configs/augment.yaml`: the D-a/D-b run configs, the language-token and empty-target trainer patches, and the augmentation (RIR RT60 0.3–1.0 s, babble/corridor at 0–10 dB, light codecs).
