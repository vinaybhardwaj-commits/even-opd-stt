# DATA

**No data is in this repo.** Reasons: consult audio, transcripts, uids and prescriptions are patient data (PHI); the repo may be shared with collaborators; and t4 disk is near full. Git holds code, method and counts-only results.

Where data lives (names only; access is by ops):
- `gs://even-prod-scribe-clips` (project even-prod): new scribe consult clips. Firestore holds `scribe_consult_transcripts` (3,245) and `scribe_consult_recordings` (1,784) as of 6 Dec 2026.
- Cloudflare R2: older ETA consult clips (about 4,000+ since 9 Sep) and the lab results bucket `eta-lab-results` (model weights under `stt-models/`).
- DB13 (Postgres, read-only SQL used by `label-scale/*`, `clinical-lexicon/`): signed prescriptions, patient/consult join keys, appointment and referral tables. Queries are in the scripts; schemas in `clinical-lexicon/out`-derived docs (`clinical-lexicon/lane-brief/BRIEF.md`).
- GCS buckets `clinical-infra-eta-labels` (Gemini/Neon label batches, prepared label audio) and `clinical-infra-eta-models` (older model packages), project clinical-infra.
- t4 working trees under `~/oc/fable/<tree>/data` hold the built training sets (jsonl, audio cuts). Not copied.
- Public speech used as a forgetting guard: FLEURS (CC-BY-4.0), LibriSpeech test-clean (400 utts) for Whisper.

Teacher labels: Saaras v4 (Sarvam) segment text; clinical spans from signed-prescription terms confirmed by Gemini audio checks (`label-scale/`). Held-out set: 600 consults (594 patients) frozen, excluded by patient key in every build.
