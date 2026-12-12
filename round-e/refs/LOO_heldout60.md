# Held-out 60: leave-one-out scoring (12 Dec 2026 06:58 IST)
Romanised CER (fillers stripped), 95% bootstrap vs Saaras v4 in the same ref ('=' tie, '-' worse, '+' better). Per-clip member lists: MANIFEST.json.
Each system is scored ONLY against a reference whose members exclude it (and its family).
| system | ref | ref members | en | hi | kn | te | all |
|---|---|---|---|---|---|---|---|
| Saaras v4 (run 1) | noS | g31p g35t g38f gt1 indic omni qwen wl3 (no Sarvam, no D-b, no v0.6) | .196 | .134 | .164 | .182 | .171 |
| Saaras v4 (run 2, noise floor) | noS | same | .196 | .135 | .162 | .182 | .170 |
| Saaras v3 | noS | same | .143 | .167 | .183 | .209 | .171 |
| D-b (Round D) | noS | same | .160 | .194 | .274 | .410 | .240 |
| Gemini 3.1 Pro | noG | saaras4 saaras3 indic omni qwen wl3 | .254 | .176 | .251 | .355 | .251 |
| Gemini 3.8 Flash | noG | same | .160 | .201 | .264 | .270 | .215 |
| Gemini Transcribe 1 | noG | same | .199 | .258 | .315 | .299 | .260 |
| Gemini 3.5 Transcribe (g35t) | noG | same | .336 | 1.063 | .598 | .531 | .609 |
| IndicConformer | noO | g31p g35t g38f gt1 saaras4 saaras3 | - | .420 | .455 | .507 | .455 |
| omniASR-LLM-7B | noO | same | .389 | .410 | .493 | .428 | .429 |
| Qwen3-ASR | noO | same | .216 | .311 | - | - | .255 |
| Whisper large-v3 | noO | same | .362 | .527 | .680 | .703 | .543 |
Saaras v4 run-to-run delta (noise floor): 0.001 all, max 0.002 (kn). Note: the reference changes per row, so compare rows only within a ref block
(Saaras v4 vs noG = .080 and vs noO = .150 shows how much a ref that contains your own family flatters you).
v0.6 uses the noS ref (scoreboard.py); its held-out row is in logs/scoreboard.txt.
