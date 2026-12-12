# Round E plan: E1 and E2 (costed) - revised 12 Dec 2026 06:45 IST with reviewer changes A-H + Vinay overrides

Goal: a local Whisper-family model that beats Saaras v4 AND "Saaras v4 + Even clinical corrector" on the pre-registered primary metric
(consult-level clinical-fact F1 vs signed Rx, PREREG.md) on fresh post-training encounters, without losing on drug/strength/schedule
recall, hallucination or loops. No human annotation anywhere. Train on everything; the final test is fresh days after the cutoff.

## Label recipe (E0 pilot; PILOT.md)
- **lite** = Gemini 3.1 Pro (prompted verbatim) + Gemini Transcribe 1 + IndicConformer-600M + Meta omniASR-LLM-7B, adjudicated by Claude
  Opus 4.6 (blinded). **No Saaras text anywhere in training labels** (Saaras v3/v4 are not members of lite; D-b, a Saaras student, is not
  either). Known-text CER: Sarvam-voice synthetic .010 vs Saaras .029; Gemini-voice .011 vs .031; Kathbath+MUCS .036 vs .050; Eka en .022
  vs .046 (all WIN except Eka hi tie).
- Rx/Scribe-note terms are spelling context only. Rx-leak control (wrong patient's Rx on 24 clips): **0 of 44 wrong-Rx drugs inserted**
  (0/17 on true Rx). Still gated in the builder: a drug in a label must be supported by >=1 member hypothesis, else it is dropped.
- Cost per audio hour on 2-3 min chunks (E0 measured): Gemini Pro 1.6 + Transcribe 0.2 + open models ~0.4 + Opus ~2.3 = **~USD 4.5/h**.
  **lite-cheap** (to validate in E1 week 0, ~USD 15): swap Pro for Gemini 3.8 Flash (0.2/h; on Even audio it scored .215 vs Pro .251 against
  the no-Gemini ref) and call Opus only when members disagree (>10% CER) -> **~USD 2/h**. E2 adds the E1 student as a member -> ~USD 1.2-1.5/h.
- Never label short rows directly (Gemini Pro is USD 12/h on 10-s clips vs 1.6/h on 3-min chunks). Align labels back to training rows with
  the Round D CTC aligner.

## Extra panel teachers (reviewer resource list 12 Dec; test on our audio before use)
- **Indic-Transcribe core** (bodhan-ai, Canary-based). Maker WER kn 7.4 / te 11.4 / hi 3.5 is unverified; E1-0 runs it on the held-out 60
  (leave-it-out ref), Kathbath/MUCS and both synthetic sets (~USD 5 Modal). Joins the panel only if it beats IndicConformer on kn/te.
- **Eka Parrotlet-a 2.5 Pro** (medical ASR). Same E1-0 test, plus Eka medical test. **Licence: MedGemma (Health AI Developer Foundations) terms
  apply to derivatives**, so any model trained on its labels inherits those terms. Use it as a teacher only if Vinay accepts that; else score-only.
## Extra data and lexicon
- Training: **IndicVoices** (AI4Bharat, ~11.2k h, human-transcribed, commercial use OK) - hi/kn/te subsets (~600-900 h) after agreement filtering.
- Score-only: Svarah (Indian-accented English), Lahaja (hi), Eka medical test, FLEURS. Never trained on.
- Synthetic drug/dose TTS with **Indic Parler-TTS** (non-Sarvam voices, local on Modal, ~USD 10 per 1,000 clips) beside the Gemini-TTS set.
- Drug lexicon: **SNOMED CT India drug codes + CDSCO approved-drug lists** + the Even formulary (via Metabase Surfer); used by the scorer's
  formulary normaliser, the label-builder drug gate, and yardstick #2's corrector.

## Data priority (E1)
1. **Teleconsults first.** Google Drive, owner scheduler@even.in (Meet recordings, mp4 AAC 48 kHz). Day counts sampled: 2025-07-16 206,
   2026-01-14 404, 2026-06-17 512, 2026-12-10 346; some days return 0 (2026-09-16, 2026-11-12: gaps or files elsewhere, e.g. GCS
   even-prod-tc-recording-data). Consistent with the reviewer's ~110k calls / ~10k+ h, 97% with Rx. Doctor-patient, telephone/VoIP band,
   heavy code-mix. **Join Meet code -> teleconsult -> signed Rx: not yet done.** Expected route is a db13 query via Metabase Surfer (appointment/teleconsult table with the Meet link or code, then prescription_uid). Asked of the parent.
2. **Runo (counsellor/sales, ~800k files) + Uno/Chord staff calls (~147k)**, est. 30-35k h, heavy kn/te/hi code-mix, numbers/costs/doses.
   Take a 2,000-5,000 h subset balanced across en/hi/kn/te (LID pass first), chosen from the reviewer's 1,000-call quality sample
   (duration, SNR, agent mix). The existing ~530 h of Saaras transcripts are not labels; call summaries are not transcripts. All relabelled.
3. Even consult audio (room recorders + Scribe app): ~550 h speech (Round D 346 h segments relabelled + ~250-300 h unused), INVENTORY.md.
4. Public: IndicVoices hi/kn/te, Kathbath te/kn train, MUCS hi-en (human labels, agreement-filtered).
Mix target for training samples: teleconsults 30-40%, Runo/Uno phone 30-40% (phone audio ~30-40% overall as the reviewer asked; teleconsult
VoIP counted separately), Even in-room/Scribe-app 20%, public <=15%; language balance en 35 / hi 25 / kn 22 / te 18 % after upsampling.

## E1 budget and schedule
| Step | Hours | With teleconsults (USD) | Without teleconsults (USD) | Days |
|---|---|---|---|---|
| E1-0 lite-cheap validation on 60 Even + 200 public + 320 synthetic | - | 15 | 15 | 0.5 |
| VAD + LID + SNR pass over candidate pools (Modal, whisper LID) | ~6,000 h scanned | 150 | 120 | 1 |
| Panel labels, teleconsults | 1,500 h | 3,000 (lite-cheap) / 6,750 (lite) | - | 2 |
| Panel labels, Runo/Uno subset | 1,500 h (no tc) or 1,000 h (with tc) | 2,000 / 4,500 | 3,000 / 6,750 | 2 (parallel) |
| Panel labels, Even consults (relabel + unused) | 550 h | 1,100 / 2,500 | 1,100 / 2,500 | 1 (parallel) |
| Public pull + filter | ~640 h | 60 | 60 | 1 |
| Training, 2 arms x large-v3 (A: continue D-b, B: fresh large-v3), ~20k steps each, 4xA100-80GB | - | 230 | 230 | 1.5 |
| Script arms (see below), +1 arm | - | 115 | 115 | (parallel) |
| Dev + fresh-days final scoring incl. yardstick #2 | - | 60 | 60 | 0.5 + days of fresh data |
| **E1 total** | ~3,000-3,600 h labelled | **~6,700 (lite-cheap) / ~14,000 (lite)** | **~4,700 / ~9,800** | **~6-7 days + 2-4 fresh days** |
Smaller E1-min: 1,000 h (500 tc + 300 Runo + 200 Even, kn/te/hi first) with lite-cheap = ~USD 2.4k.

## Output script (Vinay: native + romanised copy for kn/te/hi)
Measured on the Even held-out 60 (no-Gemini panel text, whisper-large-v3 tokenizer, per second of whole clip incl. silence; speech-only density
is ~1.3-1.5x higher, consistent with the reviewer's 18-22 tok/s): hi 8.6 -> 4.8, **kn 14.2 -> 4.8, te 14.3 -> 4.7**, en 5.0 -> 3.6 (native -> uroman).
Romanised kn/te are ~3x lighter and fit a 30-s window with room to spare.
Options (E1 trains arm R vs arm N on identical data):
- **Arm R (recommended to test): romanised target** (single Latin output, Whisper decodes stably, 30-s windows OK) + **back-transliteration
  to native** with AI4Bharat IndicXlit (open, local). Cost: +1 training arm (~USD 115) + IndicXlit eval on panel native labels (~USD 5).
  Risk: back-transliteration errors on rare words; measured as native-script CER of back-translit vs panel native labels.
- **Arm N: native target**, <=15 s windows (status quo), deterministic uroman copy for the Latin output. No extra training; keeps the
  deletion risk for kn/te.
- Dual targets (task token native|roman, one model, two passes): ~1.5x training steps (~USD 60 more), 2x decode for kn/te/hi. Kept as fallback.
Clinical facts are scored on both scripts (romanised matching is script-neutral; native matching uses formulary native spellings).

## Yardstick #2: Saaras v4 + Even clinical corrector
Saaras v4 transcript -> Claude Sonnet 4.6 corrects only drug names/strengths/schedules using the Even formulary + the patient's prior Rx
history (Pulse, via Metabase Surfer), with a no-insertion rule. Quick version: 1 day to build, ~USD 0.03 per consult -> ~USD 15 per 500-consult
final set (+ Saaras ~INR 30/h). Our model must beat it on the primary metric too.

## E2 - self-training (~6-8 days, ~USD 3-6k depending on hours)
Add the E1 student as a panel member; skip Opus where student + Flash + Transcribe 1 agree (~USD 1.2-1.5/h). Label 2,000-3,000 more hours
(rest of the Runo/Uno subset up to 5,000 h, new teleconsults daily). Noisy-student training from E1 (2 rounds if a DEV loss remains).
Speed: turbo distillation with the encoder UNFROZEN (D-c failed frozen), ~USD 60. Dev = most recent days only; final = fresh days after cutoff.

## Where Saaras v4 should fall (E0 baselines; leave-one-out refs, refs/heldout60/LOO.md; Saaras run-to-run noise floor on CER = 0.001 abs)
| Measure | E0 state | Expected |
|---|---|---|
| Clinical-fact F1 vs signed Rx (primary) | not yet measurable at scale (Meet->Rx join pending) | E1 for en/hi; E2 for kn/te |
| Drug recall (held-out, Scribe-note terms) | Saaras .955, D-b .909 | E1 |
| Number recall | Saaras .914, D-b .861 | E1 |
| Hallucination on silence/noise | Saaras .075, D-b .151, v0.6 .604 | E1 (empty-target rows + VAD gate) |
| Loops | Saaras .091, D-b .082 (tie) | E1 |
| English CER (leave-out ref) | Saaras .196, D-b .154 (w15 rp1.15; lower) | E1 |
| Hindi / Kannada / Telugu CER (leave-out ref) | Saaras .134/.164/.182 vs D-b .167/.269/.325 (w15 rp1.15) | hi E1; kn E1-E2; te E2 (romanised arm is the main lever) |
| Speed | D-b RTF ~0.04 (A10G) | acceptable; turbo in E2 |

## Affect track
AFFECT_TRACK.md: prosody (deterministic), emotion probes on the frozen E1 encoder distilled from emotion2vec+/WavLM teachers on the Mini
endpoint (patient segments after diarization), lexical LLM sentiment with the scribe rubrics; ~USD 170-270; prosody + lexical in E1 week 1,
probes after the E1 encoder is frozen. It never touches the ASR decoder or its Saaras gate. Emotion-accuracy measurement is owned by the
separate affect pilot (grokbot-affect-* apps, /workspace/affect-pilot).
