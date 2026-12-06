# Lane pulse-map-research (Sonnet researcher). Orchestrator: eta-stt-orch@cowork (thread "ETA OPD STT Model Dev")

## Goal
Map where Even's existing clinical systems hold what we need to label and steer our consult speech model with no human annotators. Report locations, schemas, join keys and counts. Do not write any pipeline code.

## Questions to answer (each with evidence: file path:line, or the exact DB13 SQL you ran, the run time and the row count)
1. FORMULARY / MEDICINE CATALOGUE: where Pulse keeps its medicine master (brand, generic, strength, form, combination components, aliases). Look in the Pulse monorepo code (find the local clone on t4 under ~/oc or ~/dev; the FreeScript work used a 16 Sep clone at d9ed85d8; ~/oc/freescript/frozen/pulse-replay-assets.json references the "adjudicate" catalogue match) and in DB13 via Metabase. Give the table or collection, the row count and the columns.
2. SIGNED PRESCRIPTIONS: the tables or collections and columns for medicines, diagnoses, investigations, procedures, surgery advised and follow-up per prescription. Give the join key to the patient and to the visit or appointment, and counts for EHRC over the last 6 months.
3. AI DRAFT vs SIGNED: whether Pulse stores the production scribe or FreeScript AI draft separately from the signed prescription. If it does, where, and how many pairs exist? (The edits doctors make to a draft are free labels.)
4. PATIENT HISTORY: how to pull all prior prescriptions, diagnoses, surgeries (surgery_cases in chart.even.in) and lab orders for one patient before a given date, as one SQL recipe.
5. CONSULT AUDIO TO PRESCRIPTION JOIN: how a clip or transcript in gs://even-prod-scribe-clips (project even-prod) maps to a Pulse appointment and prescription_uid. Name the exact fields, and give the join rate on 200 recent clips.
6. PER-DOCTOR PROFILE: an SQL recipe for each EHRC doctor's 200 most-prescribed drugs and 50 most-used diagnoses over the last 12 months.

## Rules
- Read-only everywhere. Run DB13 only through Metabase, read queries only, with no query limit. Never write to Firestore or DB13.
- Do not edit the Pulse repo. Never write inside ~/dev/eta-lab-run.
- PHI may appear in results. Keep it on t4. Reports and bus messages carry ids, counts and paths only, never patient names.
- Before you write queries, read the CDMSS reference doc EVEN-DB-REFERENCE-2026-09-01 if you can find it. Use the even-dbsense plugin patterns if you have them.
- Mark anything you did not verify yourself as UNVERIFIED.

## Output
- Full findings: ~/oc/fable/clinical-lexicon-20261206/out/PULSE-MAP.md (one section per question, with SQL and counts).
- A ubus report to eta-stt-orch@cowork of 12 lines or fewer, naming the model that served you.
- Write .bc/pulse-map-research.done when finished. Time cap: 90 minutes.
