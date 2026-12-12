# Round E pre-registration (written 12 Dec 2026, before any E1 training)

Owner: Audio Qualia (Round E executor). Reviewer: aq-support-lead. Vinay approved the reviewer changes on 12 Dec 2026.
No human transcription or human-corrected labels anywhere. Train on everything (Vinay, 12 Dec): teleconsults, Scribe-app clips,
the 572 set, Runo/Uno calls, room-recorder consults, the Round D held-out 60.

## Test sets
1. **FINAL test = fresh post-training encounters.** All teleconsults + Scribe-app consults recorded on days strictly AFTER the
   training-data cutoff date T_cut of the model under test, collected over rolling days until >=500 consults have a signed Rx
   (expected 2-4 days at teleconsult volume). Nothing recorded on or after T_cut may enter training, dev, label-recipe tuning, or
   corrector tuning (date-cutoff rule; enforced in the manifest builder by consult start time, and audited by a uid set-difference).
2. **DEV (checkpoint selection only)** = a small slice of the most recent days before T_cut (~100 consults, all four languages,
   stratified), panel-labelled. It is used only to pick checkpoints and recipes between rounds and rejoins training in the next round.
3. Secondary yardsticks (no gating): known-text synthetic (Sarvam-voiced and Gemini-voiced), public human-transcribed (Kathbath-noisy,
   MUCS, Eka medical; Svarah/Lahaja/IndicVoices test once the HF terms are accepted), torture (53 silence/noise clips, 711 Dec windows).

## Primary metric (one)
**Consult-level clinical-fact F1 vs the doctor's signed Rx**: facts = drug (brand or generic, formulary-normalised), strength, schedule/
frequency, investigations. A fact is recalled if it is present in the transcript (romanised, 1 edit per 5 chars tolerance, formulary
synonyms); precision counts transcript drug/test mentions that match no Rx fact and no formulary entry heard by any panel member as
false positives. Macro over consults, then mean; 95% CI by consult bootstrap (2,000). Scored identically for the candidate, Saaras v4,
and yardstick #2 (Saaras v4 + Even clinical corrector). Scored on BOTH output scripts (native and the romanised copy).
Panel-consensus CER is secondary: it can show parity, never a win.

## Pass bar
The candidate passes when, on the FINAL fresh-days set, consult-level clinical-fact F1 beats BOTH Saaras v4 and yardstick #2 with the
paired-bootstrap 95% CI of the difference above zero (pooled and in each language with >=50 consults), AND it is not worse (CI excludes
a loss larger than the Saaras run-to-run noise floor) on: drug recall, strength recall, schedule recall, hallucination on silence,
loop rate. Languages with <50 Rx consults are reported, not gated.

## Stop rule
- Stop a round and report when projected spend exceeds the approved round budget, or after 2 consecutive rounds with no DEV gain larger
  than the Saaras run-to-run noise floor on clinical-fact F1.
- Stop Round E entirely after E2 + one extra self-training round if the FINAL pass bar is not met; report per-measure gaps.

## Noise floor
Saaras v4 run twice on the same audio; the run-to-run absolute difference in each metric is the minimum effect we treat as real
(E0 measurement on the held-out 60 in PILOT.md; to be re-measured on the first FINAL set).
