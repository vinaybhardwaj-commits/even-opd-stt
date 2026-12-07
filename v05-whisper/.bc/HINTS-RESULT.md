# HINTS-RESULT (cb-v05-recipe-build, Sonnet 5.5, 7 Dec). Same 516 frozen consults, frozen scorers (score_v05.py = tm2, cer_by_lang.py), model work/v05Beval/best.
Prompt = <|startofprev|> + doctor's 90-day hint list (de-duplicated, frequency order, cut from the tail) + 3 decoys, <=120 tokens (115-117 seen), same prompt for every 30 s chunk of the consult; decoder prefix [sot, transcribe, notimestamps] otherwise unchanged; model never trained with prompts. Decoder: scripts/decode_consults_v05_hints.py, app even_stt_v05_hints.py (copies; originals untouched).
Gates: no-hints output identical to the original decoder on 2 consults (out/modal/eval_hintgate0); hints smoke on 3 consults, decoys present in all 3 prompts (logs in out/modal/eval_hintgate1/logs). Decode: 3 shards, guard runs v05B-hint-ev0..2, est. $5.7 total (ledger).
| | v05B plain | v05B + hints | Saaras v4 |
|---|---|---|---|
| tm2 recall overall | 0.509 [0.464, 0.554] | 0.455 [0.411, 0.500] | 0.542 [0.499, 0.587] |
| paired vs Saaras (overall) | -0.033 [-0.074, +0.006] | -0.088 [-0.130, -0.047] | 0 |
| drug recall | 0.512 [0.447, 0.579] | 0.474 [0.410, 0.534] | 0.558 [0.494, 0.621] |
| dx / test recall | 0.571 / 0.460 | 0.509 / 0.390 | 0.578 / 0.495 |
| decoy FIR (limit 0.02) | 0.013 | 0.0099 | 0.015 |
| non-decoy FIR | 0.022 | 0.020 | 0.022 |
| CER all / en / hi / kn / te (579 consults, vs Saaras text) | 0.666 / 0.481 / 0.777 / 0.748 / 0.934 | 0.655 / 0.521 / 0.750 / 0.727 / 0.896 | n/a |
| decoded chars | 3.38M | 3.21M | n/a |
Files: out/tm2_v05Bhint.json, out/cer_v05Bhint.json, out/modal/eval_v05Bhint/ft_tx; plain = out/tm2_v05B_best.json.
Verdict: NO. The hint prompt does not close the gap, it widens it (overall -5.4 pp vs plain, drug -3.8 pp, tests -7 pp; the hints-vs-plain difference was not bootstrapped paired, the intervals only partly overlap). Decoys stay under 0.02, so the harm is lost recall, not hallucinated hint terms. Likely cause (UNVERIFIED): the model was never trained with a previous-text prompt, so a 120-token list shifts decoding (en CER up 0.481 -> 0.521) instead of biasing spelling. To make hints work they have to be in training (prompted rows), which is round C work, not this decode-time test.
