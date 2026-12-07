# ROUNDB-SCORE (cb-v05-recipe-build, Sonnet 5.5, 7 Dec). v05B = v05Beval best (step 3600 by dev WER 0.5163; final step-4000 dev WER 0.5152, best/ not final scored). Frozen scorers, held-out only, no new Modal spend.
Consults: tm2 on the same 516 frozen consults for all rows (files out/tm2_*.json). CER on all 579 decoded consults with a Saaras v4 reference text (cer_by_lang.py; CER is vs Saaras text, not human). Fresh v0.6 consults in this eval: NO (ft_tx has 579 consults, 579 in heldout600.tsv, 0 in ~/oc/fable/v05-pool-20261206/fresh_heldout_v06.tsv; path out/modal/eval_v05Beval_best/ft_tx).

| | v05B best | round A best | v04 whisper (J2) | Saaras v4 |
|---|---|---|---|---|
| tm2 recall, overall (95% CI) | 0.509 [0.464, 0.554] | 0.483 [0.437, 0.528] | 0.521 [0.475, 0.567] | 0.542 [0.499, 0.587] |
| tm2 drug-term recall | 0.512 [0.447, 0.579] | 0.477 [0.412, 0.545] | 0.495 [0.426, 0.563] | 0.558 [0.494, 0.621] |
| paired recall minus Saaras | -0.033 [-0.074, +0.006] | -0.059 [-0.100, -0.020] | -0.021 [-0.062, +0.017] | 0 |
| decoy FIR | 0.013 | 0.011 | 0.012 | 0.015 |
| CER en (162 consults) | 0.481 | 0.368 | 0.358 | n/a |
| CER hi (84) | 0.777 | 0.613 | 0.640 | n/a |
| CER kn (116) | 0.748 | 0.687 | 0.699 | n/a |
| CER te (20) | 0.934 | 0.760 | 0.817 | n/a |
| CER all (579) | 0.666 | 0.544 | 0.551 | n/a |
| dev WER (600 patient-clean dev windows, best) | 0.5163 (base 0.5264) | 0.5076 | init 0.5264 (J2) | n/a |
| windows WER vs Saaras text (6,042 en held-out windows) | 0.210 [0.194, 0.232] | 0.203 [0.189, 0.219] | not decoded | n/a |
| windows tm2 recall (excl. 81 same-room: 0.634) | 0.649 [0.581, 0.708] | 0.640 [0.576, 0.701] | not decoded | n/a |
| FLEURS hi WER/CER (100 clips) | 0.251 / 0.137 | 0.317 / 0.183 | init 0.302 / 0.170 | n/a |
| FLEURS kn WER/CER | 0.529 / 0.246 | 0.603 / 0.274 | init 0.693 / 0.305 | n/a |
| FLEURS te WER/CER | 0.839 / 0.639 | 1.052 / 0.931 | init 1.051 / 0.934 | n/a |
| FLEURS en WER | 0.053 | 0.053 | init 0.053 | n/a |
Sources: out/tm2_v05B_best.json, tm2_v05A_best.json, tm2_v04_whisper.json; out/cer_v05B_best.json, cer_v05A_best.json, cer_v04_whisper.json; out/modal/eval_v05Beval_best/{score_full.log,cer.json,fleurs.json}, eval_v05A_best/*, eval_init_ref/fleurs.json; dev WER from logs/v05Beval_train.log. v04 whisper tm2/CER are the J2 decode; FLEURS "init" is the J2 init model decode.
## Reading (mine, UNVERIFIED causes)
- Clinical recall: v05B is the best of the three whisper models (+2.6 pp over A, -1.2 pp vs v04 not significant, -3.3 pp vs Saaras, CI includes 0). Drug recall 0.512 vs v04 0.495.
- CER on consults WORSENED a lot for v05B vs A and v04 (0.666 vs 0.544/0.551) in every language incl. en, while FLEURS and the windows are fine or better. v05B's total decoded text is 15% longer than A's (3.38M vs 2.93M chars over the same 579 consults). This looks like insertions/hallucination or repetition on long consult audio, not on short clips; I did not diagnose it. Check before trusting v05B as a product model.
- FLEURS hi/kn/te improved clearly over init (kn WER 0.69 -> 0.53, te 1.05 -> 0.84); te is still unusable (0.84).
- Note: orchestrator DATA-VERDICT-5 says 18 pool rows share boundary audio with 8 fresh v0.6 consults; they are in full_eval_b (this model's training data), so v06 numbers for v05B must be reported on the 89 untouched consults. Held-out600 is unaffected.
