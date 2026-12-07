# Even OPD STT v0.6 (Whisper large-v3 fine-tune, round C1 prod)

Version 0.6, 7 Dec 2026. Versioned model release; **not** a production swap of Saaras by itself.

## One-line result
Matches Saaras v4 on the frozen set; ahead on the December fresh set by 5.7 points, not statistically significant on 91 consults. (The 5.7 points is the eval build. The released prod weights measured +3.3 points on the same set, also not significant; see below.)

## Model
- Base openai/whisper-large-v3; init = v0.4 unified whisper (J2 best). Release weights = `best/` of run `v06C1prod` (step 4000, dev WER 0.5194, TRAIN_DONE 7 Dec 18:11 IST). Sharded safetensors (2 shards + index).
- Recipe, round C1: prompted rows 0.5 (decode prompt = the doctor's 90-day prior term list + 3 decoys), wrong-doctor prompts 0.1, synthetic 0.05, ext-frac 0.15 (karya_kn + spring_inx_kn public Kannada), Gemini relabel merge (script/far guards), Rx spelling fix, span weight 2.0, 4,000 steps.
- Data (manifest full_prod_c3): main 345.9 h real consult audio; ext 93.9 h public Kannada; synthetic kn/hi/te/en (63,332 rows, about 104.5 h, used at 5% of samples). Training text is Saaras v4 teacher text with Gemini relabel merged (not human transcripts).
- Decoder: `decode_v06.py` = greedy, 30 s chunks, loop guard (word n-gram run collapse) + compression-ratio retry (zlib ratio > 2.4 -> one retry at T=0.2), 220-token cap, optional `--hints <jsonl>`.

## Scores (eval build v06C1, trained on full_eval_c3)
Frozen 516 consults, spelling-agnostic matcher (SAcal): C1 0.615 vs Saaras v4 0.617 (parity); Hindi significantly ahead; fewer invented drugs (refuteC1/REFUTE.md). usual tm2: plain 0.597 [0.553, 0.639], hints 0.608 vs Saaras 0.542; paired +0.055 [+0.015, +0.092] (mostly Saaras native-script spelling, see caveat).
Fresh December set, 91 untouched consults (leak check CLEAN: 0 uid / patient matches in any manifest):
| engine | SAcal recall [95% CI] | SAcal drug | invented-term rate (405 negatives) |
|---|---|---|---|
| v06C1 eval build, plain | 0.561 [0.454, 0.667] | 0.667 | 0.0099 |
| **v06C1 PROD (released weights), plain** | **0.537 [0.426, 0.647]** | 0.611 [0.457, 0.773] | 0.0123 |
| **PROD + hints (prior 90-day list)** | 0.545 [0.441, 0.652] | 0.611 | 0.0099 |
| Saaras v4 | 0.504 [0.404, 0.600] | 0.574 | 0.0148 |
Paired vs Saaras (SAcal): eval build +0.057 [-0.021, +0.140], drug +0.093 [-0.064, +0.259]. **Prod plain +0.033 [-0.056, +0.127]**, drug +0.037 [-0.134, +0.216]; prod + hints +0.041 [-0.035, +0.125]. tm2 (usual scorer): eval build +0.146 [+0.051, +0.248]; prod plain +0.122 [+0.008, +0.238], prod hints +0.138 [+0.039, +0.245]; gap is mostly Saaras native-script spelling (SAcal lifts Saaras by +11 pts, C1 by +2).
Prod re-decode: `release06/out/fresh_score_prod.log`, same scorer and uids as the eval-build numbers. Prod weights differ from the eval build (they include the held-out consults in training), so the frozen-516 numbers do not apply to prod and were not re-run.

## Known limits
- Not significantly better than Saaras on any set with human-grade labels; 91 consults / 123 positive terms is small.
- Labels are Gemini-confirmed and training text is relabelled by Gemini, so some of the tm2 gain is spelling-style match, not recognition.
- Telugu remains weak (earlier rounds FLEURS te WER 0.84; C1 te CER 0.72). Kannada CER vs Saaras 0.66.
- 220-token cap truncates dense 30 s windows; loop guard needed (retry fired on a minority of chunks: 276 plain / 340 hints chunks across 91 consults, kept 141 / 215).
- Hints gain is small and unverified (CIs overlap).
- **Karya licence is still unconfirmed by V.** The model was trained on karya_kn data; do not treat the weights as cleared for redistribution or commercial use until it is confirmed.

## Integrity
`SHA256SUMS` lists every file. Published to R2 eta-cold/stt-models/v0.6/ and gs://clinical-infra-eta-models/even-stt-whisper-v06/.
