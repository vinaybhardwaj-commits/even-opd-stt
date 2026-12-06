# Lane norm-script-build (Sonnet builder). Orchestrator: eta-stt-orch@cowork ("ETA OPD STT Model Dev")

## Goal
Recover clinical terms that our models hear but write in the wrong form, with no retraining. Two parts:
(A) a script/language lock at decode time;
(B) a clinical text normaliser that maps spoken and transliterated variants to canonical formulary or clinical forms.

## Evidence (read first)
~/oc/fable/err-panel-20261206/err-{en,kn,hi,te}.md, with their example ids. The main findings:
- English windows: 26.5% of our words are in non-Latin script, against 5.6% for Saaras.
- Kannada: abbreviation and paraphrase misses, transliteration near-misses, script flips.
- Hindi: brand misses, English diagnoses not heard, script flips.

## Build
1. Script lock: for each window, decide the target script from the language id (forced kn for Kannada windows, and Latin for English words in code-mixed speech). Apply it at decode where the model allows a token mask (sttft-v3 CTC/RNNT heads: restrict the logits to the allowed vocab subset). Otherwise apply it as a post-step transliteration with indic_text.py and the existing xlit env (~/oc/fable/sttft-v3-20261205/scripts/build_xlit_env.sh). Keep native-script Indic words native. Move only Latin-origin clinical and English words to Latin.
2. Normaliser: build a canonical lexicon from the Pulse formulary (DB13 medicines: brand_name, generic_name; see ~/oc/fable/clinical-lexicon-20261206/out/sql-results/R1-10h17.md; ask eta-stt-orch@cowork over ubus to run SQL), plus medical_investigations and medical_procedures names, plus common abbreviations (CBC, LFT, HbA1c, USG, MRI and so on). Generate variants per entry: case, spacing, Indic transliterations via the xlit env, and common Indian brand-suffix forms. Match with tm2-style fuzzy rules. Map to canonical ONLY when confidence is high. Log every substitution.
3. ANTI-OVERFIT RULE: build and tune ONLY on training and dev transcripts (never the 572 held-out). Freeze the rules, then score the 572 ONCE.
4. FAIRNESS RULE: apply the identical normaliser to Saaras v4 transcripts as well, and report both engines with and without it. A gain that only exists for us is reported separately.
5. Score with ~/oc/fable/termmetrics-v2-20261206/tm2.py and ~/oc/fable/sttft-v2-20261205/extra/score_ftfill.py (WER and clinical recall with bootstrap CIs; decoy hallucination rate).
   - Models: Indic v0.1 (ft_v2 hint and nohint), Whisper EN v0.1 (ft_best), Saaras.
   - Also report with and without the 81 overlap windows (~/oc/fable/whisperft-ctx-20261206/out/refute/lb-refute-data/heldout_windows_in_train.json).
6. Unit tests: 20 hand-written cases per language, including negatives (common words that must NOT be rewritten).

## Rules
- Read-only on the other trees. Work in ~/oc/fable/norm-script-20261206.
- PHI stays on t4. Indian-language judgement uses Sarvam if needed.
- No pkill -f or pgrep -f self-matching. No hard deletes.

## Output
- out/NORM-RESULTS.md: a table of engine × {raw, +lock, +norm, +both} with recall, WER, decoy rate and CIs.
- A ubus report to eta-stt-orch@cowork of 10 lines or fewer, naming the model that served you.
- .bc/norm-script-build.done when finished. Time cap: 3 hours.
