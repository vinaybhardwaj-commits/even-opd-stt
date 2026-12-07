# even-stt v0.5 (Whisper large-v3 fine-tune)

Versioned model release (artifact + card). **This is NOT a replacement for Saaras in production.**

## Verdict (read first)
- Clinical term recall (tm2, 516 frozen consults): **0.509** vs Saaras v4 **0.542**. Paired difference -0.033, 95% CI **-0.074 .. +0.006** (CI includes 0, but the point estimate is below Saaras).
- Drug-term recall: **0.512** vs Saaras v4 **0.558**.
- **It does not replace Saaras for doctors.**
- **Telugu is unusable** (FLEURS te WER 0.84).
- Decode-time hint prompts HURT (see below). Do not use them with this model.

## Model
- Base: openai/whisper-large-v3. Fine-tune init: J2 best (v04 unified whisper, step 3528, dev WER 0.5262).
- Round B recipe, prod build: run `v05Bprod2`, manifest `full_prod_b2`, 4000 steps, `--synth-frac 0.15 --span-w 2.0`. Weights = `best/` (state.json: step 4000, dev WER 0.5191). TRAIN_DONE confirmed.
- Data (full_prod_b2): main 89,651 rows / 346.1 h (v04 sources, recover, pool 5,255 rows / 13.6 h, retx patch, 6,043 held-out windows with Saaras v4 teacher text) + synthetic 63,332 rows / 104.5 h used at 15% of samples (kn/hi/te/en). Rows with terms 877. Details: recipe/.bc/RUN-ME-ROUNDB.md, manifests/full_prod_b2/report.json.
- Labels are Saaras v4 text (teacher), not human transcripts; CER/WER below are vs Saaras text.
- Files: sharded safetensors (model-0000{1,2}-of-00002 + index), HF tokenizer/config files, SHA256SUMS. Decoder: `decode_v05.py`.

## Scores: IMPORTANT, eval build
Scores are from the **eval build** (`v05Beval`, same recipe, held-out consults excluded from training). The prod build above includes the held-out windows in training, so it must not be scored on the old held-out. Prod2 itself has no consult decode; the numbers are expected, not measured, for these weights.

| | v05B (eval build) | round A | v04 whisper (J2) | Saaras v4 |
|---|---|---|---|---|
| tm2 recall overall (95% CI) | 0.509 [0.464, 0.554] | 0.483 | 0.521 | 0.542 [0.499, 0.587] |
| drug recall | 0.512 [0.447, 0.579] | 0.477 | 0.495 | 0.558 [0.494, 0.621] |
| decoy FIR | 0.013 | 0.011 | 0.012 | 0.015 |
| FLEURS hi WER / kn WER / te WER / en WER | 0.251 / 0.529 / **0.839** / 0.053 | 0.317 / 0.603 / 1.052 | 0.302 / 0.693 / 1.051 | n/a |

### Consult CER vs Saaras text (579 consults), raw vs with loop guard
Raw greedy decoding (220-token cap, no guard) loops, mostly in Latin script ("Yes Yes ...", "okay okay ...") (debugB/ROOT-CAUSE.md). The loop guard (word n-gram runs n=1..8, >=3 copies -> 2) is in `decode_v05.py`; it needs no retraining and does not change tm2 (measured offline on existing decodes).

| CER | all | en | hi | kn | te |
|---|---|---|---|---|---|
| v05B raw | 0.666 | 0.481 | 0.777 | 0.748 | 0.934 |
| **v05B + loop guard** | **0.492** | 0.297 | 0.546 | 0.676 | 0.772 |
| round A raw / guarded | 0.544 / 0.463 | 0.368 / 0.266 | 0.613 / 0.533 | 0.687 / 0.670 | 0.760 / 0.723 |
| J2 raw / guarded | 0.551 / 0.478 | 0.358 / 0.262 | 0.640 / 0.559 | 0.699 / 0.687 | 0.817 / 0.761 |

After the guard v05B is still about 0.03 CER worse than round A (more Latin-script output in non-loop text). Known open defect shared by all whisper models: `max_new_tokens=220` truncates about a third of 30 s windows; raising it is untested and only safe together with the guard.

### Decode-time hints (HINTS-RESULT): NO
Prompt with the doctor's term list: tm2 recall 0.455 (vs 0.509 plain), paired vs Saaras -0.088 [-0.130, -0.047], drug 0.474 (vs 0.512), tests 0.390 (vs 0.460). Decoys stay under 0.02, so the harm is lost recall. The model was never trained with prompts.

## Caveats
- v05Beval best is step 3200 (dev 0.5163); ROUNDB-SCORE says 3600 (debugB correction).
- 18 pool rows share boundary audio with 8 fresh v0.6 consults (in training); report v0.6 only on the 89 untouched consults.
- Causes of the Latin-script drift are UNVERIFIED (synth 15% is the leading suspect).

## Integrity
SHA256SUMS in this directory. Smoke: 3 consults decoded on a T4 with decode_v05.py, guard active.
