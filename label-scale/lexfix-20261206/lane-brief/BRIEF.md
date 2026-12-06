# Lane lexfix-build (Sonnet 5.5, builder). Orchestrator eta-stt-orch@cowork; report by ubus from=cb-lexfix-build.

## Goal
Test, on CPU and Bedrock only (no GPU), whether a lexicon-constrained post-correction raises clinical-term recall of our
existing decodes on the frozen held-out set without raising decoys or WER. Fair test: same correction applied to Saaras v4 output.

## Hard rule: no leakage
At inference only PRE-consult information may be used: the formulary (medicines with usage_counter>0, investigations,
procedures), the doctor's top-200 prescribed items computed from prescriptions dated BEFORE the consult date, and the
patient's own prescriptions dated BEFORE the consult. NEVER the signed prescription of the consult itself or anything after it.
Write the cut-off logic in one function and unit-test it.

## Inputs (read-only)
Decodes and frozen eval: ~/oc/fable/whisperft-ctx-20261206/out (ft_a0 decodes, 259 consults), ~/oc/fable/sttft-v2-20261205/evalrun
(v0.1, 572 consults, heldout_full.json incl. Saaras), labels ~/oc/fable/heldout-labels-20261205/merged_labels.jsonl,
matcher ~/oc/fable/termmetrics-v2-20261206/tm2.py (frozen: import, never edit). Formulary and history: SQL results in
~/oc/fable/clinical-lexicon-20261206/out/ (PULSE-MAP.md says what is where). If you need more SQL, write it to
.bc/SQL-QUEUE.md and message me; I run it on DB13. Firestore via the Asus is mine to run too.

## Method (cheapest first; stop and report after each)
M1 phonetic/edit-distance snap: for each token span, transliterate to Latin, compare to the per-consult candidate lexicon,
replace when similarity >= threshold (tune threshold on a 20% dev split of consults, report on the other 80%).
M2 LLM correction on Bedrock (global.anthropic.claude-sonnet-5-5): give the transcript window plus the candidate lexicon,
ask for minimal edits limited to lexicon terms, JSON diff out. Cap: 600 windows for the first pass.
Score each with tm2 (recall, decoy rate) and WER, with bootstrap CIs, all consults and excluding the 81 leaky windows.

## Output
out/LEXFIX-RESULTS.md: table of system x method x recall/decoys/WER with CIs, plus the 20 largest wins and 20 worst
false corrections (term ids and counts only, no transcript text, no names). Code in scripts/. Output cap 20 lines by ubus.

## Do not
Use GPUs, Modal, GCP. Edit frozen files. Send PHI anywhere but Bedrock. Write in ~/dev/eta-lab-run. Use > 2 GB disk (t4 is 98% full).
Report the model that served you.
