# NORM-RESULTS: script lock + clinical normaliser, held-out scored once with frozen rules

Model that served this lane: Sonnet 5.5. Held-out consults scored: 512 (512 of the 572 held-out consults have complete labels and all three consult engines). Bootstrap = consults resampled, 1000x, 95% CI in brackets, seed 7. Rules, thresholds and lexicon were fixed on train/dev text only before this run (see Method).

Conditions: raw = engine output as is; +lock = script lock (post-decode); +norm = clinical normaliser; +both = lock then norm. The identical code ran on every engine (Saaras included).

## Summary (read first)

- **Normaliser (+norm):** recall up on every consult engine, small. 512 consults: ft_v2_hint +0.9 pp [+0.2, +1.9], ft_v2_nohint +1.5 pp [+0.6, +2.6], Saaras +0.8 pp [+0.2, +1.5]. Decoy rate moves by at most +0.1 pp. Gains appear in kn and hi; en-IN is unchanged.
- **Script lock (+lock):** recall effect ~0 (tm2 romanises first, so it cannot see script). It does remove the non-Latin words in English consults and cuts agreement-WER vs Saaras by 3 to 5 pp (post-hoc section A). On Whisper EN v0.1 it is a no-op: that model never emits non-Latin script.
- **Decode-time mask:** the CTC head is already masked per segment language; forcing the consult language on 246 mis-routed segments gave 0 net recall change (post-hoc B).
- **+both:** ft_v2_hint +1.4 pp [+0.5, +2.5], ft_v2_nohint +1.7 pp [+0.6, +2.9], Saaras +0.6 pp [0.0, +1.4].
- **Fairness:** the identical normaliser also lifts Saaras (+norm CI excludes 0), so the gain is not ours-only. Ours gains roughly twice as much in points, but the CIs overlap, so a larger gain for us is not established.
- **Not closed:** the gap to Saaras (0.39 vs 0.55 recall) is almost untouched; normalisation recovers ~1.5 pp of it. The causes it cannot reach (under-decode, unheard brands, English diagnoses not heard) need decode or data work. The Pulse formulary was not in the lexicon (Method).
- Whisper EN v0.1 is the strongest engine we own on English (0.62 recall, WER 0.207 vs Saaras text); the normaliser does nothing for it.


## Consult engines, held-out set (n=512 consults)

| engine | cond | recall (tm2) | decoy rate | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|
| ft_v2_hint | raw | 0.381 [0.342, 0.423] | 0.015 [0.011, 0.019] | - | - |
| ft_v2_hint | lock | 0.385 [0.346, 0.427] | 0.015 [0.011, 0.019] | +0.005 [+0.000, +0.010] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | norm | 0.390 [0.351, 0.430] | 0.016 [0.012, 0.020] | +0.009 [+0.002, +0.019] | +0.001 [+0.000, +0.002] |
| ft_v2_hint | both | 0.394 [0.356, 0.435] | 0.016 [0.012, 0.020] | +0.014 [+0.005, +0.025] | +0.001 [+0.000, +0.002] |
| ft_v2_nohint | raw | 0.375 [0.336, 0.415] | 0.011 [0.008, 0.015] | - | - |
| ft_v2_nohint | lock | 0.376 [0.338, 0.416] | 0.011 [0.008, 0.015] | +0.002 [-0.003, +0.006] | +0.000 [-0.001, +0.001] |
| ft_v2_nohint | norm | 0.390 [0.351, 0.431] | 0.011 [0.008, 0.015] | +0.015 [+0.006, +0.026] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | both | 0.391 [0.352, 0.432] | 0.012 [0.008, 0.015] | +0.017 [+0.006, +0.029] | +0.000 [-0.001, +0.001] |
| saaras_fill | raw | 0.544 [0.506, 0.589] | 0.017 [0.013, 0.022] | - | - |
| saaras_fill | lock | 0.544 [0.504, 0.589] | 0.017 [0.013, 0.022] | +0.000 [-0.005, +0.004] | +0.000 [+0.000, +0.001] |
| saaras_fill | norm | 0.552 [0.513, 0.594] | 0.017 [0.013, 0.022] | +0.008 [+0.002, +0.015] | +0.000 [+0.000, +0.000] |
| saaras_fill | both | 0.550 [0.511, 0.593] | 0.017 [0.013, 0.022] | +0.006 [+0.000, +0.014] | +0.000 [+0.000, +0.001] |

## Consult engines, excl. consults with overlap windows (n=493 consults)

| engine | cond | recall (tm2) | decoy rate | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|
| ft_v2_hint | raw | 0.375 [0.333, 0.414] | 0.015 [0.011, 0.019] | - | - |
| ft_v2_hint | lock | 0.378 [0.336, 0.417] | 0.015 [0.011, 0.019] | +0.003 [+0.000, +0.008] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | norm | 0.385 [0.342, 0.425] | 0.016 [0.012, 0.020] | +0.010 [+0.002, +0.020] | +0.001 [+0.000, +0.002] |
| ft_v2_hint | both | 0.388 [0.345, 0.429] | 0.016 [0.012, 0.020] | +0.013 [+0.004, +0.024] | +0.001 [+0.000, +0.002] |
| ft_v2_nohint | raw | 0.369 [0.328, 0.407] | 0.011 [0.008, 0.016] | - | - |
| ft_v2_nohint | lock | 0.370 [0.329, 0.411] | 0.011 [0.008, 0.015] | +0.002 [-0.003, +0.008] | +0.000 [-0.001, +0.001] |
| ft_v2_nohint | norm | 0.385 [0.342, 0.426] | 0.011 [0.008, 0.016] | +0.016 [+0.006, +0.027] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | both | 0.386 [0.344, 0.428] | 0.012 [0.008, 0.016] | +0.018 [+0.005, +0.030] | +0.000 [-0.001, +0.002] |
| saaras_fill | raw | 0.538 [0.493, 0.582] | 0.017 [0.012, 0.021] | - | - |
| saaras_fill | lock | 0.538 [0.493, 0.583] | 0.017 [0.013, 0.021] | +0.000 [-0.005, +0.005] | +0.000 [+0.000, +0.001] |
| saaras_fill | norm | 0.546 [0.501, 0.588] | 0.017 [0.012, 0.021] | +0.008 [+0.002, +0.015] | +0.000 [+0.000, +0.000] |
| saaras_fill | both | 0.545 [0.499, 0.588] | 0.017 [0.013, 0.021] | +0.006 [-0.002, +0.015] | +0.000 [+0.000, +0.001] |

## Consult engines, lang en (n=147 consults)

| engine | cond | recall (tm2) | decoy rate | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|
| ft_v2_hint | raw | 0.438 [0.373, 0.504] | 0.015 [0.008, 0.024] | - | - |
| ft_v2_hint | lock | 0.451 [0.385, 0.520] | 0.015 [0.008, 0.024] | +0.013 [+0.000, +0.030] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | norm | 0.438 [0.373, 0.504] | 0.015 [0.008, 0.024] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | both | 0.451 [0.385, 0.520] | 0.015 [0.008, 0.024] | +0.013 [+0.000, +0.030] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | raw | 0.433 [0.371, 0.500] | 0.013 [0.006, 0.022] | - | - |
| ft_v2_nohint | lock | 0.438 [0.372, 0.507] | 0.013 [0.006, 0.022] | +0.004 [-0.010, +0.021] | +0.000 [-0.002, +0.003] |
| ft_v2_nohint | norm | 0.433 [0.371, 0.500] | 0.013 [0.006, 0.022] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | both | 0.438 [0.372, 0.507] | 0.014 [0.007, 0.023] | +0.004 [-0.010, +0.021] | +0.001 [-0.002, +0.005] |
| saaras_fill | raw | 0.634 [0.563, 0.695] | 0.022 [0.012, 0.033] | - | - |
| saaras_fill | lock | 0.638 [0.568, 0.700] | 0.023 [0.013, 0.034] | +0.004 [+0.000, +0.014] | +0.001 [+0.000, +0.003] |
| saaras_fill | norm | 0.634 [0.563, 0.695] | 0.022 [0.012, 0.033] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| saaras_fill | both | 0.638 [0.568, 0.700] | 0.023 [0.013, 0.034] | +0.004 [+0.000, +0.014] | +0.001 [+0.000, +0.003] |

## Consult engines, lang kn (n=104 consults)

| engine | cond | recall (tm2) | decoy rate | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|
| ft_v2_hint | raw | 0.286 [0.190, 0.388] | 0.009 [0.003, 0.016] | - | - |
| ft_v2_hint | lock | 0.286 [0.190, 0.388] | 0.009 [0.003, 0.016] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | norm | 0.294 [0.197, 0.393] | 0.009 [0.003, 0.016] | +0.008 [+0.000, +0.025] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | both | 0.294 [0.197, 0.393] | 0.009 [0.003, 0.016] | +0.008 [+0.000, +0.025] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | raw | 0.254 [0.167, 0.347] | 0.007 [0.002, 0.014] | - | - |
| ft_v2_nohint | lock | 0.254 [0.167, 0.347] | 0.007 [0.002, 0.014] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | norm | 0.270 [0.180, 0.367] | 0.007 [0.002, 0.014] | +0.016 [+0.000, +0.036] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | both | 0.270 [0.180, 0.367] | 0.007 [0.002, 0.014] | +0.016 [+0.000, +0.036] | +0.000 [+0.000, +0.000] |
| saaras_fill | raw | 0.397 [0.304, 0.500] | 0.012 [0.004, 0.021] | - | - |
| saaras_fill | lock | 0.389 [0.291, 0.500] | 0.012 [0.004, 0.021] | -0.008 [-0.028, +0.000] | +0.000 [+0.000, +0.000] |
| saaras_fill | norm | 0.421 [0.328, 0.522] | 0.012 [0.004, 0.021] | +0.024 [+0.000, +0.054] | +0.000 [+0.000, +0.000] |
| saaras_fill | both | 0.405 [0.308, 0.510] | 0.012 [0.004, 0.021] | +0.008 [-0.019, +0.036] | +0.000 [+0.000, +0.000] |

## Consult engines, lang hi (n=78 consults)

| engine | cond | recall (tm2) | decoy rate | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|
| ft_v2_hint | raw | 0.366 [0.268, 0.465] | 0.016 [0.006, 0.029] | - | - |
| ft_v2_hint | lock | 0.366 [0.268, 0.465] | 0.016 [0.006, 0.029] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | norm | 0.396 [0.300, 0.490] | 0.016 [0.006, 0.029] | +0.030 [+0.000, +0.081] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | both | 0.396 [0.300, 0.490] | 0.016 [0.006, 0.029] | +0.030 [+0.000, +0.081] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | raw | 0.376 [0.284, 0.461] | 0.008 [0.002, 0.016] | - | - |
| ft_v2_nohint | lock | 0.376 [0.284, 0.461] | 0.008 [0.002, 0.016] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | norm | 0.406 [0.307, 0.500] | 0.008 [0.002, 0.016] | +0.030 [+0.000, +0.083] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | both | 0.406 [0.307, 0.500] | 0.008 [0.002, 0.016] | +0.030 [+0.000, +0.083] | +0.000 [+0.000, +0.000] |
| saaras_fill | raw | 0.485 [0.380, 0.582] | 0.012 [0.004, 0.022] | - | - |
| saaras_fill | lock | 0.485 [0.380, 0.582] | 0.012 [0.004, 0.022] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| saaras_fill | norm | 0.485 [0.380, 0.582] | 0.012 [0.004, 0.022] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| saaras_fill | both | 0.485 [0.380, 0.582] | 0.012 [0.004, 0.022] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## Consult engines, lang te (n=17 consults)

| engine | cond | recall (tm2) | decoy rate | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|
| ft_v2_hint | raw | 0.250 [0.000, 0.500] | 0.024 [0.000, 0.055] | - | - |
| ft_v2_hint | lock | 0.250 [0.000, 0.500] | 0.024 [0.000, 0.055] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | norm | 0.250 [0.000, 0.500] | 0.024 [0.000, 0.055] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_hint | both | 0.250 [0.000, 0.500] | 0.024 [0.000, 0.055] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | raw | 0.167 [0.000, 0.455] | 0.016 [0.000, 0.040] | - | - |
| ft_v2_nohint | lock | 0.167 [0.000, 0.455] | 0.016 [0.000, 0.040] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | norm | 0.167 [0.000, 0.455] | 0.016 [0.000, 0.040] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ft_v2_nohint | both | 0.167 [0.000, 0.455] | 0.016 [0.000, 0.040] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| saaras_fill | raw | 0.333 [0.111, 0.556] | 0.024 [0.000, 0.062] | - | - |
| saaras_fill | lock | 0.333 [0.111, 0.556] | 0.024 [0.000, 0.062] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| saaras_fill | norm | 0.333 [0.111, 0.556] | 0.024 [0.000, 0.062] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| saaras_fill | both | 0.333 [0.111, 0.556] | 0.024 [0.000, 0.062] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

WER is not reported for the consult engines: held-out consults carry only term labels, no full reference transcript, and Saaras is the only reference candidate (it would score itself). WER is reported for the English Whisper windows below.

## Whisper EN v0.1 (hf_best_fp16, no-prompt decode ft_a0), all 259 English windows' consults

WER reference = Saaras v4 English text (as in the ctx lane); it is a pseudo-reference, so WER measures agreement with Saaras. n=259 consults.

| cond | WER | recall (tm2) | decoy rate | ΔWER vs raw | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|---|
| raw | 0.207 [0.194, 0.221] | 0.622 [0.553, 0.684] | 0.020 [0.012, 0.028] | - | - | - |
| lock | 0.207 [0.194, 0.221] | 0.622 [0.553, 0.684] | 0.020 [0.012, 0.028] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| norm | 0.207 [0.194, 0.221] | 0.622 [0.553, 0.684] | 0.020 [0.012, 0.028] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| both | 0.207 [0.194, 0.221] | 0.622 [0.553, 0.684] | 0.020 [0.012, 0.028] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## Whisper EN v0.1 (hf_best_fp16, no-prompt decode ft_a0), excl. 81 overlap windows (WER) / consults owning them (recall, decoy)

WER reference = Saaras v4 English text (as in the ctx lane); it is a pseudo-reference, so WER measures agreement with Saaras. n=239 consults.

| cond | WER | recall (tm2) | decoy rate | ΔWER vs raw | Δrecall vs raw | Δdecoy vs raw |
|---|---|---|---|---|---|---|
| raw | 0.211 [0.197, 0.227] | 0.617 [0.548, 0.681] | 0.020 [0.013, 0.028] | - | - | - |
| lock | 0.211 [0.197, 0.227] | 0.617 [0.548, 0.681] | 0.020 [0.013, 0.028] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| norm | 0.211 [0.197, 0.227] | 0.617 [0.548, 0.681] | 0.020 [0.013, 0.028] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| both | 0.211 [0.197, 0.227] | 0.617 [0.548, 0.681] | 0.020 [0.013, 0.028] | +0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## Fairness: does the gain exist only for us?

Δrecall vs raw, held-out set (CI excludes 0 = significant at 95%):

| engine | Δrecall +norm | Δrecall +lock | Δrecall +both |
|---|---|---|---|
| ft_v2_hint | +0.009 [+0.002, +0.019] | +0.005 [+0.000, +0.010] | +0.014 [+0.005, +0.025] |
| ft_v2_nohint | +0.015 [+0.006, +0.026] | +0.002 [-0.003, +0.006] | +0.017 [+0.006, +0.029] |
| saaras_fill | +0.008 [+0.002, +0.015] | +0.000 [-0.005, +0.004] | +0.006 [+0.000, +0.014] |

## Substitution counts (all held-out windows)

| engine|cond | rule counts |
|---|---|
| ft_v2_hint|both | lock_latin=34427, lock_script=12816, norm_exact=2374, norm_fuzzy=46, norm_ph2=91 |
| ft_v2_hint|lock | lock_latin=34427, lock_script=12816 |
| ft_v2_hint|norm | norm_exact=2663, norm_fuzzy=57, norm_ph2=91 |
| ft_v2_nohint|both | lock_latin=38285, lock_script=13407, norm_exact=293, norm_fuzzy=49, norm_ph2=95 |
| ft_v2_nohint|lock | lock_latin=38285, lock_script=13407 |
| ft_v2_nohint|norm | norm_exact=326, norm_fuzzy=58, norm_ph2=106 |
| saaras_fill|both | lock_latin=8952, lock_script=4726, norm_exact=393, norm_fuzzy=29, norm_ph2=68 |
| saaras_fill|lock | lock_latin=8952, lock_script=4726 |
| saaras_fill|norm | norm_exact=402, norm_fuzzy=29, norm_ph2=67 |
| whisper_en|both | norm_exact=39, norm_fuzzy=3, norm_ph2=11 |
| whisper_en|norm | norm_exact=39, norm_fuzzy=3, norm_ph2=11 |

## Post-hoc (added after the main table; frozen rules, nothing re-tuned)

### A. Agreement-WER vs Saaras text, en-IN consults (n=147), ft_v2 engines

Pseudo-reference (Saaras), whole-consult text, Whisper English normaliser. CIs are unpaired bootstrap bands; a paired test was not run. Lower is better.

| engine | cond | agreement WER [95% CI] | non-Latin word share |
|---|---|---|---|
| ft_v2_hint | raw | 0.555 [0.523, 0.585] | 0.2588 |
| ft_v2_hint | lock | 0.525 [0.495, 0.557] | 0.0001 |
| ft_v2_hint | norm | 0.554 [0.522, 0.584] | 0.2541 |
| ft_v2_hint | both | 0.525 [0.494, 0.557] | 0.0001 |
| ft_v2_nohint | raw | 0.563 [0.530, 0.593] | 0.2797 |
| ft_v2_nohint | lock | 0.509 [0.479, 0.542] | 0.0001 |
| ft_v2_nohint | norm | 0.562 [0.530, 0.593] | 0.2791 |
| ft_v2_nohint | both | 0.509 [0.479, 0.542] | 0.0001 |

Reading: the lock removes the non-Latin words in English consults (25.9% / 28.0% -> 0.01%) and lowers agreement-WER by 3.0 pp (hint) and 5.3 pp (nohint). The normaliser alone changes WER by under 0.2 pp. Because the reference is Saaras, this shows our English windows move toward Saaras's Latin spelling, not that they are right.

### B. Decode-time lock: forced-language re-decode of mis-routed IC segments (nohint, CPU)

103 consults contain 246 forced segments (of 263 mis-routed in all held-out Indic consults; the rest belong to consults outside the labelled common set).

| segments | recall (raw text) | recall (+both) | decoy |
|---|---|---|---|
| original GPU decode (ft_v2_nohint) | 0.301 | 0.333 | 0.0103 |
| CPU re-decode, original routing (control) | 0.295 | 0.327 | 0.0103 |
| CPU re-decode, consult language forced | 0.295 | 0.327 | 0.0118 |

Forced vs control: Δrecall +0.000 [+0.000, +0.000], Δrecall after +both +0.000 [+0.000, +0.000], Δdecoy +0.001 [+0.000, +0.005]. Control vs original GPU decode: Δrecall -0.006 [-0.022, +0.000] (CPU fp32 vs GPU bf16 noise).

Reading: forcing the consult language at decode changed no labelled term's hit/miss (0 net), and the decoy rate rose by ~0.15 pp (CI includes 0). On these 246 segments the mis-routing does not cost clinical recall; the rest of the 'wrong script' text is not recoverable by a mask (it is the wrong sounds, not the wrong letters).

## Method (what was built, what was tuned on what)

- **Lexicon** (`norm/build_lex.py`, 2,875 entries): train-side only. Source = `lexicon_v1.json` (160,615 signed prescriptions; 100 consults excluded): 405 generics, 991 brands, 1,208 investigations, 224 diagnoses, plus 47 hand-written abbreviations (CBC, LFT, HbA1c, USG, MRI ...). **Deviation from the brief:** the Pulse DB13 formulary export (medicines, `medical_investigations`, `medical_procedures`) was requested from eta-stt-orch over ubus but had not arrived when rules were frozen, so it is NOT in the lexicon. The builder picks up `R3-*.tsv` automatically if they land; that would be a new version and needs a new scoring. No held-out label term was read into the lexicon.
- **Variants** (`build_xlit.py`): ai4bharat xlit (the existing `venv_xlit`) forward-transliterates 1,541 lexicon tokens to hi/kn/te, plus letter-name spellings of abbreviations (C B C -> sibisi). Matching is on tm2 phonetic keys (`roman`, `ph`, `ph2`), so case, spacing and native-script spellings fold together.
- **Script lock** (post-decode, `lock_tokens`): English context (consult lang en, or decoder segment lang en): every non-Latin word -> Latin by phonetic snap to the English vocabulary of the train windows (else plain romanisation). Indic consult (kn/hi/te): a word in a *different* Indic script -> the target script (script-to-script, same sounds). Native words stay native; Latin words stay Latin. `none`-language consults get only the segment-language rules.
- **Decode-time lock** (`forced_decode.py`): the IndicConformer CTC head already restricts logits to the segment language's vocab slice (`Masks.lang_logprobs`); wrong-script text arises when the router sends a segment to the wrong language slice. 263 held-out IC segments (kn consults: 166 routed te, 37 routed hi; hi consults: 28 te, 25 kn; te consults: 4 kn, 3 hi) were re-decoded on CPU (fp32, nohint greedy) with the consult language forced. A control re-decodes the same segments on CPU with the original routing, so GPU-bf16 vs CPU-fp32 noise is not credited to the lock. The hint (word-spotter) mode was not re-run. No GPU or VM was used.
- **Normaliser** (`norm_tokens`): greedy longest span (<=3 words) over the transcript; high-confidence only: exact phonetic key (>=5 chars, unique entry, span length equal to the entry's word count), or vowel-folded key (single token, >=8 chars, also fuzz>=80), or fuzzy ratio >= 91 (native script) / 93 (Latin), >=5 above the runner-up. Never rewrites: real English words (train vocabulary), common words (`protect`/`avoid` lists), frequent native-script words except on exact key, case/spacing-only changes. Expansions ("liver function test") are never rewritten to abbreviations. Every substitution is logged (rule, src, dst, kind, score) to `work/subs_<engine>.jsonl` (transcript text: stays on t4).
- **Anti-overfit**: thresholds were set on `tests/fp_train.py` (substitutions per 1k words and the pair list on 2,500 Indic and 2,500 English TRAIN windows: 3.38 -> 2.29 per 1k Indic, 1.75 -> 0.14 per 1k English as FP classes were removed) and on a 2-fold back-conversion check of the English snap on train words (0.529 exact on unseen words; a learned reverse index from xlit forms scored 0.510, so it is switched off). Frozen checksums: `out/FROZEN.md5`. Held-out was touched by a 6-consult plumbing smoke (outputs not inspected) and then scored once (`run_eval.py`). Section "Post-hoc" below was added after seeing the main table; no rule changed afterwards.
- **Scoring**: tm2 recall ("full" config: term + aliases + heard_as, +-20 s window around the label time) and decoy rate (negative rows, >=5 phonetic chars, not generic), exactly as `run_v2.py`; Whisper EN windows follow `score_ctx.py` (WER vs Saaras English text). Bootstrap over consults, 1,000 resamples, seed 7.

## Limits and caveats

- 512 consults (not 572): those with complete labels and all three consult engines. Positives n~476; a +1.5 pp change is ~7 terms. CIs are wide, especially te (17 consults) and kn.
- tm2 already romanises every script before matching, so a script lock cannot raise tm2 recall much by construction; its value shows in WER and readability, which cannot be measured against a ground truth here (no reference transcripts for held-out consults). The agreement-WER vs Saaras below is a pseudo-reference.
- Whisper EN v0.1 (`ft_a0` decodes) emits no non-Latin script at all, so lock and norm were no-ops there. The 26.5% non-Latin figure in err-en belongs to the ft_v2 / mini IndicConformer engine.
- Lexicon is the signed-Rx vocabulary, not the full Pulse formulary (see Method). Brand misses that the lexicon lacks stay missed (err-en cause 4a; err-hi brand misses).
- Not addressed (outside text normalisation): under-decode / dropped segments, English diagnoses never heard, paraphrase ("sugar test"), dose numbers.
- Unit tests: `tests/test_norm.py`, 80 cases (20 each en/kn/hi/te, 8 negatives or more per language). 78 pass; 2 fail and are reported as is: Devanagari "टू" snaps to "too" instead of "to" (homophones, same phonetic key), and "एक्स रे" gives "ex re" instead of "x ray". An earlier failing case (Kannada Thyroxine) passed after the lexicon gained its xlit variants, not by editing the test.
