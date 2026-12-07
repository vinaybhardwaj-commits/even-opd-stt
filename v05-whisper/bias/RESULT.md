# bias/RESULT.md (Sonnet 5.5, claude-sonnet-5-5, 7 Dec 2026)
Same 516 frozen consults, frozen scorer score_v05.py (unchanged). Hints = doctor's top-30 items from the 90 days strictly before the consult + 3 decoys; the consult's own Rx was never used at decode or correction time.

| | tm2 recall [95% CI] | drug recall | dx / test | decoy FIR | non-decoy FIR | paired vs Saaras [95% CI] |
|---|---|---|---|---|---|---|
| plain v05B | 0.509 [0.464, 0.554] | 0.512 [0.447, 0.579] | 0.571 / 0.460 | 0.0130 | 0.0217 | -0.033 [-0.074, +0.006] |
| exp1 (lexicon correction, thr 0.85) | 0.506 [0.461, 0.551] | 0.512 [0.447, 0.579] | 0.571 / 0.450 | 0.0130 | 0.0217 | -0.036 [-0.077, +0.003] |
| exp2 (trie boost b=1, loop guard) | 0.521 [0.474, 0.566] | 0.523 [0.460, 0.587] | 0.578 / 0.480 | 0.0130 | 0.0217 | -0.021 [-0.061, +0.018] |
| exp3 (exp2 + exp1) | 0.518 [0.472, 0.563] | 0.523 [0.460, 0.587] | 0.578 / 0.470 | 0.0130 | 0.0217 | -0.024 [-0.065, +0.014] |
| Saaras v4 | 0.542 [0.499, 0.587] | 0.558 [0.494, 0.621] | 0.578 / 0.495 | 0.0148 | 0.0217 | 0 |

**Verdict: no variant beats Saaras.** Best is exp2 at +1.2 pp over plain, still -2.1 pp vs Saaras with a CI that includes 0. The plain-vs-exp2 gain is not bootstrapped paired and is well inside the CIs. Decoy FIR stays <= 0.02 everywhere (exp2 b=1 has the same decoy and non-decoy FIR as plain). Exp1 and exp3 corrections do not help.

## Deviations (honest notes)
- **Dev set is 53 consults, not 60.** It is the decoded consults outside the 516 (579 decoded minus 516 scorable) that have prior hints and a signed Rx (53 of 63). They have no complete tm2 labels, so tuning used a proxy: own-signed-Rx forms found as exact Latin words, and hint forms emitted that are not in that Rx. This proxy is weak (it ignores native script). Rx was used only on dev consults for tuning.
- Exp1 threshold 0.85 (net rewrites-to-Rx minus other rewrites: +16; 0.8: -15, 0.9: -5). Applied once to the 516: 273 rewrites on plain, 284 on exp2.
- Exp2 b tuned from {1,2,3,4} on dev: b=1 (+1 own-Rx hit, no extra non-Rx hint emissions); b=2/3/4 added 4/8/10 extra non-Rx hint emissions.
- Greedy decoding: the "failure-penalty undo" is implicit (boost applies only while a partial match is alive; scores are not accumulated).
- Loop guard = debugB/collapse.py applied per chunk; max_new_tokens 220 kept as in plain. tm2 is unaffected by the guard (ROOT-CAUSE.md).
- Gates: single-b run with b=0 identical to the plain decode on 3 consults (29/29, 16/16, 61/61 windows, A100); original decoder rerun also identical. A run decoding b=0 and b=2 in one process drifted (cause not found), so every job ran one b. Smoke at b=2 on 3 consults changed 8/29, 7/16, 27/61 windows.
- Spend: gates ~ $0.2, dev 4 jobs ~ $2, 516 shards $4.32 (ledger).
Files: bias/work/tm2_exp{1,2,3}.json, work/exp{1,2,3}_tx, scripts/decode_consults_v05_bias.py, even_stt_v05_bias.py, exp1.py, apply1.py.
