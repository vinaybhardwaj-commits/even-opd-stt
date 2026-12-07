# v05B long-audio "insertion" debug: ROOT CAUSE (Opus 5.5, claude-opus-5-5, 7 Dec 2026)

## One sentence
v05B does **not** loop more often than round A. The decoder is greedy with no repetition guard and a hard 220-token cap per 30 s chunk. When B degenerates, it loops in **Latin script** ("Yes Yes…", "okay okay…", "The city of Bangalore is a city of … and cultures and cultures…"), where A and J2 loop in native script ("ಹೌದು ಹೌದು…"). At the same 220-token budget a Latin loop is about 840 chars and a native loop about 135. That accounts for all of B's +15% text and about 76% of its CER regression.

Confidence: **high** for the mechanism (measured on the existing decodes, no GPU). **Medium/UNVERIFIED** for which training change pushed B's filler and loop text towards Latin. The only big A→B difference is synth 15%, plus pool, retx and 4,000 vs 2,800 steps. No ablation was run.

## Corrections to the brief's premises
- Round A had the **same init** as B: `/home/eta/oc/fable/unified-v04-20261206/work/whisper/best`, the J2 best (logs/launch_roundA*.log, logs/v05Beval_train.log). Round A also used `--span_w 2.0`. The real A→B training differences are **`--synth_frac 0.15` (A: 0.0; 19,043 synth samples of 128k)**, 3,832 pool rows, 329 retx rows and 4,000 vs 2,800 steps.
- The decoders are the same. A and J2 ran `modal-20261206/patches/decode_heldout_m.py`; B ran `recipe/scripts/decode_consults_v05.py`. The diff is only the SHARD line (decode_consults_v05.py:7).
- v05Beval best is **step 3200** (dev 0.5163, "NEW BEST" at 00:42:39 in logs/v05Beval_train.log), not step 3600 as ROUNDB-SCORE says.

## Evidence (all 579 consults, 12,814 windows of 30 s; scripts s1.py–s4.py and collapse.py in this dir)
| | A best | v05B best | J2 |
|---|---|---|---|
| total chars | 2,919k | 3,372k (+15.4%) | 2,967k |
| **total decoded tokens** (large-v3 tokenizer) | **1,746,930** | **1,738,077** | **1,725,373** |
| windows at the 220-token cap (≥215 tok) | 5,696 | 5,479 | 5,189 |
| loop windows (collapse removes >100 ch) | 1,481 | **1,302** | 2,332 |
| … of which Latin script / native | 253 / 1,226 | **766** / 534 | 389 / 1,938 |
| chars in loops (removed by collapse) | 379k | **720k** | 455k |
| top loop tails | ಹೌದು×702, ಹ್ಞೂ×252, okay×86 | Yes×255, ಹ್ಞೂ×235, okay×163+71 | ಹೌದು×914, वाला×168 |
| "city of Bangalore" hallucination windows | 0 | 84 | 0 |
| "okay" words in kn / hi / te consults | 2,142 / 3,124 / 203 | 6,635 / 11,805 / 1,615 | 2,273 / 2,094 / 460 |
| Latin share of chars in kn / hi / te consults | 0.31 / 0.43 / 0.35 | 0.44 / 0.54 / 0.55 | 0.37 / 0.54 / 0.50 |

- Token budgets are equal, so B does not emit more tokens. Its extra characters come from Latin tokens packing more chars.
- B–A by window class: windows where neither model hits the cap give +47k chars. Windows where only B hits the cap give +127k. Windows where both hit the cap give +228k at **identical tokens** (1,084,853 vs 1,084,778), which is pure script shift inside capped and looping windows. On windows where neither model runs past 700 chars, B/A = **0.998**.
- Spread across languages: B/A char ratio en 1.10, hi 1.21, kn 1.18, te 1.35, none 1.17. Short last windows (<10 s) show none of it. 60% of the extra text sits in the top 10% of consults.
- Labels (step 3, full sets, plus 200-row samples of pool and retx): EOS is always appended (train_v05.py:59). No timestamp tokens, no labels over 30 s, no loops (pool 13 of 3,832 loopy rows, retx 0). Chars/s are normal. Scripts match main (pool kn 91% Kannada, retx hi 60% Devanagari). Synth is short (p50 5.8 s, max 15.8 s), one sentence each, no "okay" and no "Bangalore". **No label defect explains it.**
- The audio-energy proxy (s2.py) is crude and did not separate silence well. The token analysis above is what settles it.

## Effect of the fix, measured offline (frozen cer_by_lang.py and score_v05.py on loop-collapsed copies of the existing decodes)
| CER vs Saaras | raw A | raw B | raw J2 | **collapsed A** | **collapsed B** | collapsed J2 |
|---|---|---|---|---|---|---|
| all | 0.544 | 0.666 | 0.551 | 0.463 | **0.492** | 0.478 |
| en | 0.368 | 0.481 | 0.358 | 0.266 | 0.297 | 0.262 |
| hi | 0.613 | 0.777 | 0.640 | 0.533 | 0.546 | 0.559 |
| kn | 0.687 | 0.748 | 0.699 | 0.670 | 0.676 | 0.687 |
| te | 0.760 | 0.934 | 0.817 | 0.723 | 0.772 | 0.761 |

tm2 does not change with collapse: B 0.509, drug 0.512, decoy FIR 0.013, non-decoy FIR 0.0217, the same as raw. A stays 0.483. After collapse the B–A CER gap shrinks from 0.122 to 0.029. The rest is B's genuinely higher Latin share in non-loop text (romanised or English words where Saaras writes native script) plus non-exact hallucinations.

## The fix (smallest first)
1. **Decode-side loop guard (fixes the CER regression; no retraining).** In `decode_consults_v05.py:21-22`, after `batch_decode`, collapse word n-gram runs (n=1..8, ≥3 consecutive copies → 2 copies), as in `debugB/collapse.py`. Copy the decoder; never edit the original. Expected: CER all 0.666 → about 0.49 (measured), tm2 unchanged. The better variant, not tested on GPU: re-decode a chunk when gzip compression ratio > 2.4 or the 220-token cap is hit, using `no_repeat_ngram_size=0`, `repetition_penalty≈1.1` or temperature fallback (0.2, 0.4). That may also recover real content in place of loops, so tm2 could rise slightly. UNVERIFIED.
2. **A separate defect shared by every whisper model (A, B, J2):** `max_new_tokens=220` (decode_consults_v05.py:21) truncates about 4,200 windows of real, non-loop speech per model, roughly a third of all windows (A 4,175, B 4,421, J2 2,979). The trainer allows 440 label tokens (train_v05.py:56). Raise the cap to about 440, **only together with fix 1**; otherwise loops double in length. This probably costs tm2 recall in every whisper row of the table. Not measured.
3. Training side (UNVERIFIED cause of the Latin drift): the only material mix change is synth at 15% (train_v05.py:107, `--synth_frac 0.15`). Ablation for a future round: B's recipe with synth_frac 0, or pool-only. Do not retrain to fix this CER regression; fix 1 covers it.

## prod2
**Very likely the same defect.** v05Bprod2 used the same init, `--synth_frac 0.15` with the same 63,332-row synth file, 4,000 steps and span_w 2.0 (logs/v05Bprod2_train.log). Any consult decode of it through the same greedy decoder (220 cap, no guard) will show it. No prod2 consult decode exists to measure. Fix 1 applies unchanged.

## Not done
No Modal run: steps 1–3 left only one live hypothesis, and the effect of the decode-side fix was measured offline. No files in recipe/ were edited. ubus was not used.
