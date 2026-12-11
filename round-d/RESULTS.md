# Round D results (ED-4), 12 Dec 2026

**Model: D-b = Whisper large-v3 from v0.6 C1, trained on fused labels, checkpoint 1500 (picked on dev only).**
**Decoder recommendation: 15 s windows (10-15 s quiet cuts) + CT2 `repetition_penalty` 1.15**, run the same way for every model.
There are no human labels anywhere: references come from the AI panel, the tts torture set has known text, and dev labels are Saaras-v4-aligned.
All numbers are counts and rates only. Full tables are in `results/phase2_results.md`.

## Frozen 60 + torture, w15 rp1.15, paired cluster bootstrap 95% CI vs v0.6 on the same decoder
| metric | v0.6 C1 | D-b ckpt_1500 (auto LID) | D-c ckpt_1000 (record only) |
|---|---|---|---|
| CER all (rom) | .2662 | **.2248 WIN** -0.0415 [-0.058, -0.028] | .2639 tie |
| CER en | .1811 | .1524 WIN -0.029 | .1752 tie |
| CER hi | .2254 | .1876 tie -0.038 [-0.096, +0.002] | .2251 tie |
| CER kn | .3289 | **.2836 WIN** -0.045 [-0.068, -0.025] | .3271 tie |
| CER te | .4013 | .3335 WIN -0.068 | .4026 tie |
| CER clean-audio subset | .2547 | .2300 WIN | .2682 LOSS |
| kn deletion rate (rom char ops) | .140 | .117 | .120 |
| number recall | .824 | .874 WIN | .869 WIN |
| drug recall (signed-Rx subset) | .944 (1.0) | .944 tie (1.0) | .944 (1.0) |
| dec loop rate | .063 | .082 tie +0.018 [-0.007, +0.047] | .094 LOSS |
| halluc non-empty | .604 | **.151 WIN** | .094 WIN |
| tts dose digits | .755 | **.906 WIN** | .896 WIN |
| tts decimals lost | .50 | .50 tie | .50 tie |
| decode s (A10G, 28,663 s audio) | 693 (RTF .024) | 1,163 (RTF .041) | 740 (RTF .026) |

Oracle language gives the same result for D-b (CER .2216 at rp1.1, LID .95 auto vs 1.0 oracle).
At the old decoder (w30, rp 1.0), D-b also beats v0.6: CER .3431 vs .3771 (WIN). kn is a tie there (-0.028 [-0.057, +0.002]), te and hi WIN, halluc .11 vs .45, dose .891 vs .745.
Dev (selection set) CER: v0.6 .3208, D-a best .3116, D-b ckpt_1500 .2948, D-c ckpt_1000 .3355.

## Why 15 s windows (the Kannada finding)
Whisper tokens per audio second in the labels: en 3.4, hi 11.1, **kn 18.5, te 22.4**. A 27.5 s kn window needs about 508 tokens, but the decoder only has 448 positions.
So models learn to stop early, and **kn errors at w30 were about 80% deletions** (v0.6 del .414; D-a .472, because D-a wrote English words in Kannada script, which costs more tokens).
This is not cap truncation (0 cap hits), not LID (oracle gives the same), and not Saaras bias.
w15 cuts kn deletions to .12-.15 and helps every language. v0.6 alone goes from .3771 at w30 to .2803 at w15.
Repetition penalty 1.15 lowers loops for every model at no CER cost. v0.6 dec loop: .149 (w20, rp 1.0), .083 (w15, rp1.1), .063 (w15, rp1.15).

## D-b recipe
- Labels:
  - Agreement v4~v0.6 (57,713 rows).
  - Saaras v3 tie-break vote (14,928). We used v3 because the base labels are already v4, so a v4 rerun would just copy them; v3 is an independent-ish third vote. Correlated-term check: v0.6-only hint terms 1.6% vs Saaras-only, which is larger.
  - Opus fusion of 3-way splits (23,132 high/medium kept; low dropped).
- Data changes: plus 12,317 concatenated 20-29.5 s rows (token-filtered ≤420). The kn read-speech ext share went from 0.12 to 0.06.
- Training: same recipe as D-a (lr 5e-6, 4000×32, aug, learned language token). Details are in DATA_CARD.md.

## D-c failure analysis (turbo student)
Setup: the D-b encoder, frozen, plus the openai large-v3-turbo 4-layer decoder. lr 1e-5, 3000×32 on H100:2.
- Dev was best at step 1000 (.3355) and did not improve after: 2000 .3499, 2500 .3378, 3000 .3416. It stayed worse than v0.6 on dev (hi LOSS).
- On the frozen 60 it only ties v0.6, and it loses on clean audio, dec loop and tts CER (.039 vs .021).
- Likely cause: a capacity/mismatch limit. The pretrained turbo decoder was co-trained with the turbo encoder, not this encoder. With the encoder frozen, the 4-layer decoder cannot adapt to it, and 4 layers have too little capacity for kn/te script density.
- Speed gain is small: 740 s vs D-b 1,163 s. The 32-layer encoder dominates decode time, so a 4-layer decoder buys little at w15.
- To revisit: unfreeze the top encoder layers, use sequence-level KD from D-b outputs, or try a smaller-encoder student.

## Artifacts (private Modal volume `grokbot-round-d`, workspace ale-83049)
- `/export/round-d-D-b-ckpt1500-ct2-fp16` (CT2 float16, the model). HF weights: `/work/D-b/ckpt_1500`.
- `/export/round-d-D-c-ckpt1000-ct2-fp16` (record only). Baseline: `/models/v06-ct2`.
- Code on branch `round-d`: `data/` (relabel, vote, fuse, concat), `train/`, `eval/` (eval_modal `--win 15 --rp`, score_v2, kn_diag, adapt_combine, make_results).
- The Mini v0.6 endpoint was not changed. Saaras stays in live Scribe.
