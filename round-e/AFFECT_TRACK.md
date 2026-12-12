# Round E affect track (sentiment, audio mood/emotion, lexical + prosodic analysis)

Scope add from Vinay (12 Dec 2026). Kept off the ASR critical path: the ASR decoder, its training data and its gate against Saaras v4
are not touched. Everything here reads the frozen Round E encoder and the transcripts. No human labels anywhere.

## (a) Prosody, deterministic (no labels)
- Inputs: audio + word timestamps from the Round E model (CT2 word timestamps) + diarization from `diarize.llmvinayminihome.uk`.
- Features per speaker turn and per consult: F0 median/range/slope (parselmouth), energy RMS + dynamic range, speaking rate (syllables/s
  from word timestamps), articulation rate, pause count/length distribution, interruptions/overlap, talk share doctor vs patient,
  response latency after doctor questions, eGeMAPS v02 (openSMILE, 88 features) for comparability.
- Normalisation: per-speaker z-scores within the consult (raw pitch/energy mostly measure the mic and the speaker, not the mood).
- Cost: CPU only. ~0.05 CPU-h per audio hour on Modal (~USD 0.01/h) -> USD 5-10 for all ~900 h of Even consults. 1 day to build.

## (b) Emotion heads on the frozen Round E encoder (distilled from a teacher panel)
- Teachers: emotion2vec_plus_large and Aniemore wavlm-emotion-v1-crosslingual on the Mini endpoint
  (`emotion.llmvinayminihome.uk/inference?model=emotion2vec|wavlm`). Patient-speech segments only (after diarization).
- Student: small probes (attention-pool + 2-layer MLP, ~2 M params) on frozen Round E encoder layers (pick the layer by teacher agreement
  on a dev split). Targets are the teachers' soft distributions (KL), not argmax labels, plus prosody features as auxiliary inputs.
- Known issues and the fix for each:
  - Labels pile up in the middle (54.7% "flat"; WavLM neutral in 24/27 windows): train on soft targets, report valence/arousal as
    continuous scores, and calibrate per-consult deltas (change from the patient's own baseline) instead of absolute classes.
  - emotion2vec saturates: temperature-scale its logits on a held-out split; drop windows where it is >0.95 on one class from the
    distillation loss weight; fuse with WavLM by agreement weighting.
  - Patient audio is thin: pool all patient turns per consult (median ~2-4 min), and skip consults under 30 s of patient speech
    (report coverage instead of guessing).
  - Pre-registered test 11 showed voice features added -0.019 AUROC for surgery booking: treat voice as unproven. No claim of predictive
    value until a pre-registered test beats the text-only model (see evaluation).
- Cost: teacher inference on the Mini is free (local) but slow; on ~150 h of patient speech ~1-2 days of Mini time off-peak (eta-* first).
  Probe training: 1x L40S, ~1 h, ~USD 3. Building + eval: 2-3 days.

## (c) Lexical sentiment via LLM over the transcript
- Rubrics: `/workspace/scribe-rubrics/` (consult tonality v0, chair-affect v0.2, surgical pitch v0, Hope customer-care sentiment v1).
- Model: Claude (Sonnet 4.6 for scale, Opus 4.6 for the gold re-check) on Bedrock over the Round E transcript (diarized, with doctor/patient
  roles). Output per consult: rubric axes (frustration, confusion, distress, reassurance, flat) with evidence quotes.
- Cost: Sonnet ~USD 0.03-0.05 per consult -> ~USD 150-250 for all ~5,000 consults; Opus only on the gold sets (~USD 5).

## Evaluation (no new humans)
Ownership: the emotion-accuracy measurement (teacher agreement, gold sets) is owned by the separate affect pilot
(grokbot-affect-* Modal apps, /workspace/affect-pilot), which is running now. Round E does not duplicate it: it hands the pilot the frozen
E1 encoder features, word timestamps and transcripts, and adopts the pilot's protocol and numbers. The plan below is the protocol we expect it to cover.
1. Teacher agreement: probe vs teacher panel on a held-out consult split (soft-label KL, Spearman on valence/arousal, macro-F1 vs teacher
   argmax restricted to windows where both teachers agree). Target: probe agrees with the teacher consensus at least as well as the two
   teachers agree with each other.
2. Existing gold sets: `/workspace/gs-tc-cohort-2026-09-04/scores/gold/INDEX.md` (frustration 5, confusion 4, distress 7,
   high-reassurance 2, flat-control 4, pitch 8; the brief's path under scribe-rubrics/scores does not exist on the box). Measure: does
   each axis rank its gold consults above the flat controls (AUROC per axis, with the tiny n reported as such), for lexical, prosody and
   probe scores separately and fused.
3. Prediction tests (pre-registered before running): surgery booking (repeat test 11 with the new features), follow-up no-show, and
   complaint/feedback flags where available via Metabase Surfer. Report AUROC deltas vs the text-only model with bootstrap CIs; voice
   features ship as a signal only if the CI excludes zero.
- Total affect-track cost: ~USD 170-270 (mostly lexical LLM over all consults; can be limited to new consults to cost ~USD 20/month).
- When it lands: prosody + lexical in E1 week 1 (they need only transcripts/timestamps); emotion probes after the E1 encoder is frozen
  (E1 end, ~day 6-8); gold + prediction evaluation 1-2 days after that.
