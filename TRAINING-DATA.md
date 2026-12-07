# Even OPD STT: training and evaluation data, by model version

Written 2026-12-06 by the stt-traindata-research lane (Sonnet 5.5). For the private repo `even-opd-stt`.

**Counts and descriptions only.** No consult, encounter, patient or doctor ids, names, phone numbers, transcript text or file lists appear here.

**Citations.** Every number cites the t4 file it came from, as a path relative to `~/oc/fable`.
- "(computed)" means I calculated it with a short script from the named manifest, and the rows were not copied.
- "(report)" means the number is copied from a report file the build wrote.
- Anything I could not verify is marked **UNVERIFIED**.

**None of this data is in git.** It lives on t4 under `~/oc/fable/...`. See section 8.

## 0. Conventions and caveats that apply to every version

- **Segments.** In v0.1 to v0.3 a "segment" (utt) is one teacher-transcribed utterance of 1 to 20 s.
- **v0.4 windows.** In v0.4 a "window" packs consecutive utterances of one consult into at most 30 s.
- **Recording period.** The first and last consult dates are the `ist_date` folder of each consult's clip path (`audio.path` or `audio.ist_date` in `*/data/index.jsonl`). They are IST consult days (computed).
- **Rooms.** Rooms are the `room_slug` in the same path. Counts are consults per room, sorted high to low, with no room names.
- **Hospital or site.** No hospital or site field exists in any manifest I read, only OPD room slugs. **UNVERIFIED:** which hospital or site each room belongs to.
- **Doctors.** No train or dev manifest carries a doctor id. The only doctor field is in the 600 held-out consults (`nextevent-v2-20261205/heldout600.tsv`). **UNVERIFIED:** the number of distinct doctors in every training and dev set.
- **Consent, deleted and muted.** I found no consent, deleted or muted filter in any data builder. I grepped `sttft-v3-20261205/scripts`, `sttft-v3-20261205/labeler`, `v03-pool-20261206/scripts`, `whisperft-20261206/scripts` and `unified-v04-20261206/scripts`. **UNVERIFIED:** whether consent, deleted or muted status was honoured upstream, in the consult-clip index or the prod-scribe sync.
  - The v0.3 pool "clean" gate does exclude pool consults whose patient key is unknown or whose class is not clean. That is an identity gate, not a consent gate (`v03-pool-20261206/data/resolve_report.json`).
- **Human labels.** The builders and labelers I read use no human transcription or annotation. Teachers are Saaras v4 (speech to text) and Gemini 4 Hydrogen, Neon and Carbon (term labels and window re-transcription). **UNVERIFIED:** that no human labels exist anywhere. I only read the builders.
- **Audio source.** Every training manifest (v0.1 to v0.4) cuts audio from the ETA consult clips.
  - Each clip is one `consult.flac` per consult under `~/eta-data/consult/clips/<ist_date>/<room>/<consult>/`, with an R2 mirror at `consult-clips/...` (R2 remote `ea:eta-audio/consult-clips`, per `labelrun-v2-20261205/HOWTO.md`).
  - Every index row has `audio.kind = "cutter"` (computed from `*/data/index.jsonl`).
  - The Whisper build also reads the Saaras tracks under `~/eta-data/reb/<date>/<room>/_consults/<consult>/tracks/` ("reb" = the room recorder tapes).
  - No training manifest reads `gs://even-prod-scribe-clips` directly. t4 mirrors that bucket nightly (`prodsync/sync.sh`, 1,851 files, 2.22 GB at the 2026-12-06 04:25 sync, `prodsync/sync.log`). Four v0.1 consults carry the tag `source=prod_scribe` in `sttft-v2-20261205/data/index.jsonl`, but their audio still comes via the cutter path. **UNVERIFIED:** whether any bucket audio is in any training set.
- **Held-out set** (section 6): 600 consults, 594 patients, defined in `nextevent-v2-20261205`. Every version except the Whisper wall-clock case excludes it by uid and by patient (computed, section 6).

## 1. Version map

| Version | Model | Data directory (under `~/oc/fable`) |
|---|---|---|
| v0.1 | IndicConformer-600M CTC fine-tune (encoder and shared CTC head) | `sttft-v2-20261205` |
| v0.2 | IndicConformer RNNT and CTC | `sttft-v3-20261205` (VM copies under `gcp-evac-20261206/eta-ft-gpu5`) |
| v0.3 | Data build only (pool of new labelled consults). Not trained alone; folded into v0.4 | `v03-pool-20261206` |
| v0.4 | Unified model (English, Kannada, Hindi, Telugu) with its own SentencePiece vocabulary. Conformer and Whisper large-v3 configs in `unified-v04-20261206/cfg` | `unified-v04-20261206` (VM copy under `gcp-evac-20261206/eta-ft-gpu6`) |
| Whisper EN v0.1 | whisper-large-v3-turbo English consult fine-tune | `whisperft-20261206` |
| Whisper levers | Lever A (prompts, no training) and Lever B (clinical-weighted fine-tune) | `whisperft-ctx-20261206` |
| v0.5 | Whisper large-v3 round B prod build (see §5b) | `v05-20261206/recipe/manifests/full_prod_b2` |
| Round C0 | Whisper large-v3 with hint prompts, training in progress (see §5c) | `v05-20261206/recipe/manifests/full_prod_c2` |
| Label sources | Held-out term labels, held-out definition | `heldout-labels-20261205`, `nextevent-v2-20261205` |
| Next pool | v0.5 pool and clinical lexicon: briefs only, nothing built | `v05-pool-20261206`, `clinical-lexicon-20261206` |

`v0.3` has no trainer of its own in the directories I read. Its manifests (`v03-pool-20261206/data/utts.jsonl`) are read by the v0.4 builder. **UNVERIFIED:** whether v0.3 was ever trained as a standalone model.

## 2. v0.1: IndicConformer CTC fine-tune (`sttft-v2-20261205`)

### 2.1 Audio, period and rooms
- **Source.** ETA consult clips (cutter), R2 plus t4 local. Segments are cut to 16 kHz mono FLAC under `data/audio` (`sttft-v2-20261205/scripts/cut_audio.py`).
- **Consult universe.** 529 consults indexed and processed, 391 with utterances (`data/prep_report.json`, report).
- **Period.**
  - Train consults: 2026-09-10 to 2026-12-02.
  - Dev consults: 2026-09-10 to 2026-11-30.
  - Both from the index `ist_date` (computed).
- **Rooms.** Train spans 8 rooms with consults per room 124, 72, 54, 26, 20, 19, 16, 5. Dev spans 8 rooms with 20, 10, 5, 4, 2, 2, 2, 1 (computed).

### 2.2 Size
Computed from `data/train.jsonl` and `data/dev.jsonl`, after CTC alignment filtering. This matches `data/align_report.json` (`kept_train_utts` 6,837, `kept_train_hours` 16.2, `kept_dev_utts` 801, `kept_dev_hours` 1.8).

| Split | Consults | Distinct patients | Segments | Hours | Doctors |
|---|---|---|---|---|---|
| train | 336 | 285 | 6,837 | 16.24 | UNVERIFIED |
| dev | 46 | 40 | 801 | 1.79 | UNVERIFIED |

| Language | Train segments | Train h | Dev segments | Dev h |
|---|---|---|---|---|
| Hindi | 3,367 | 7.72 | 375 | 0.94 |
| Kannada | 2,783 | 6.81 | 419 | 0.84 |
| Telugu | 687 | 1.71 | **7** | 0.01 |

- **Segment length (s), min / median / p95 / max (computed).**

| Language | min | median | p95 | max |
|---|---|---|---|---|
| all train | 1.00 | 6.82 | 19.12 | 20.0 |
| all dev | 1.00 | 6.14 | 18.84 | 20.0 |
| Hindi train | 1.0 | 6.42 | 18.94 | 20.0 |
| Kannada train | 1.0 | 7.22 | 19.2 | 20.0 |
| Telugu train | 1.0 | 7.24 | 19.32 | 20.0 |

- **Public speech mix.** Alongside consult audio, training mixes about 20% public speech per batch (`sttft-v2-20261205/scripts/train_ctc.py` docstring). The set is ai4bharat/IndicVoices with 4,669 segments, 14.74 h: Kannada 1,581 (5.25 h), Hindi 1,588 (4.70 h), Telugu 1,500 (4.79 h) (computed from `data/public_ids.jsonl`). It is not part of the consult counts above.
  - License stated in `scripts/public_data.py`: CC-BY-4.0. **UNVERIFIED** (taken from the script docstring).
  - FLEURS dev audio is used only as a forgetting guard in dev evaluation (`out/sweep_result.json` `fleurs`).

### 2.3 Labels
- **Teacher.** Saaras v4 segment text (`index.jsonl` `saaras_mode`: transcribe or codemix). Latin words are transliterated into the native script with IndicXlit 1.1.3, and digits are spelled out in the native script (`out/pkg/README.md`).
- **Clinical-term correction.**
  - 729 windows were re-transcribed by Gemini 4 Neon (Vertex batch, `data/neon_jobs.json`: 2 batch jobs). Their decisions were spliced into the teacher text:
    - 357 replaced, 339 spliced.
    - 429 windows actually changed (1.348 h).
    - 8,541 clinical tokens in the final text, 2,106 added versus the teacher text, 213 of those from the real lexicon or candidate list.
    - 6 discarded for length ratio, 23 for script mismatch, 1 as a canary.
    - (`data/merge_report.json` and `data/window_decisions.jsonl`, report and computed.)
  - Term labels: 49 term labels were seen (`data/align_report.json` `labels_seen`). 3 were applied as replaced spans and 3 as inserted spans (`corr_replaced`, `corr_inserted`).
- **Prescription spelling hints.** Neon is given a "spelling hints" list (`scripts/neon_prompt.txt`) built from the consult's PRE-consult history plus the Even clinical lexicon, never the same consult's prescription (`scripts/prep_hints.py` docstring).
  - The same hint rule applies to the hint-mode evaluation decode only. Training targets use no hint at inference.
- **Human labels.** None found.

### 2.4 Filters (`data/prep_report.json`, report; `data/align_report.json`, report)
- **Language tag.** From the Saaras segment language. Only kn, hi and te are kept.
- **Length and rate.**
  - Dropped: 95 segments over 20 s, 32 short (<1 s), 70 implausible speaking rate.
  - Dropped: 628 with a foreign script (a script not matching the tagged language), 79 with a number that could not be spelled.
- **Alignment gate.** CTC-Viterbi alignment of the teacher text against the base model: 1,992 segments dropped (NLL or CER thresholds, `dropped_alignment_total`; also 239 token-rate and 23 unknown-token drops).
- **Dedup.** Segment ids unique (`utts.jsonl`).
- **Silence and VAD.** Segments are the Saaras utterance boundaries. No separate VAD step in the training build. The labeller (not the trainer) uses Silero VAD (`labelrun-v2-20261205/HOWTO.md`).
- **Consent, deleted and muted.** See section 0: **UNVERIFIED**.

### 2.5 Splits
- **Dev.** 46 consults from patients not in train (train and dev patient overlap 0, computed). Dev is a patient-level hold-out taken from the labelrun split (`labelrun-v2-20261205/split.tsv`: 2,479 consults, 1,790 patients, patient-level split train 1,434 / dev 180 / test 176) (computed). **UNVERIFIED:** the exact rule that put these 46 consults in dev (only the split table was inspected).
- **Held-out evaluation.** 600 consults, 594 patients (definition in section 6). Eval was scored on 572 of the 600, the ones that have Mini transcripts (`sttft-v2-20261205/evalrun/results_v2.md`).
- **Leakage checks.**
  - Zero held-out uids and zero held-out patients in train or dev (computed).
  - Zero of the 176 split.tsv "test" patients in train or dev (computed).
  - `refute-sttft-v2-20261205/NOTES.md` line 8 reports zero overlaps (uid, patient, decode segs, audio paths).
- **Room and wall-clock overlap.** **UNVERIFIED** for the Indic models. The same-room, same-time check that found the Whisper leak (section 6.3) was never run on Indic manifests.

### 2.6 Clinical-term coverage
- 729 Neon windows over 164 consults: 698 `clin_token` windows, 47 `neon_yes`, 7 `jury_yes`, with 171 distinct event terms (computed from `data/windows.jsonl`).
- Train segments carrying a positively labelled term (`labs` non-empty): 35 train segments and 1 dev segment, 34 distinct terms (computed from `data/utts.jsonl` joined to the aligned train and dev).
- Clinical slots in the aligned text: 977 (`align_report.json` `clin_slots`). Of these, 396 had the audio choose a different form than the teacher.
- Number slots: 4,843, with 2,624 spoken in English (`number_slots_english_chosen`).

### 2.7 Where it lives
t4 `~/oc/fable/sttft-v2-20261205/data/` (1.7 GB of cut audio under `data/audio`). Not in git. VM training copy: a GPU VM (gpu3) that has since been released. **UNVERIFIED:** whether that VM or its disk still exists.

## 3. v0.2: IndicConformer RNNT (and CTC) (`sttft-v3-20261205`)

### 3.1 Audio, period, rooms
- **Source.** The same ETA consult clips. Index of 2,047 consults after removing 259 canary-hit, 3 without an audio source, and the held-out consults (`data/index_report.json`, `data/universe_report.json`, report).
- **Universe categories** (`data/universe_report.json`).
  - "old": the 529 v0.1 consults.
  - "A": 984 consults with Pulse prescription links.
  - "B": 172 consults.
  - "C": 585 consults.
  - 135 labelled consults had no text.
  - Excluded: 532 held-out uids, 159 held-out patients, 198 test-split patients.
- **Period.** Train consults 2026-09-09 to 2026-12-02; dev consults 2026-09-10 to 2026-12-02 (computed).
- **Rooms.** Train spans 9 rooms with consults per room 386, 295, 229, 126, 95, 78, 67, 65, 2. Dev spans 9 rooms with 50, 36, 23, 21, 14, 12, 8, 4, 2 (computed).

### 3.2 Size (final, after alignment filter)
Computed from `data/train.jsonl` and `data/dev.jsonl`. This matches `out/data_hours_final.json` (train 71.15 h, dev 6.98 h) and `data/align_report.json` (29,746 and 3,075 segments).

| Split | Consults | Patients | Segments | Hours |
|---|---|---|---|---|
| train | 1,343 | 998 | 29,746 | 71.15 |
| dev | 170 | 128 | 3,075 | 6.98 |

| Language | Train segs | Train h | Dev segs | Dev h |
|---|---|---|---|---|
| Hindi | 13,453 | 31.96 | 1,197 | 2.71 |
| Kannada | 13,375 | 32.33 | 1,630 | 3.76 |
| Telugu | 2,918 | 6.85 | 248 | 0.51 |

- **Segment length (s), min / median / p95 / max** (computed).

| Set | min | median | p95 | max |
|---|---|---|---|---|
| train | 1.00 | 7.12 | 19.00 | 20.0 |
| dev | 1.00 | 6.46 | 18.84 | 20.0 |

- **Doctors.** UNVERIFIED.
- **Mix.** The same 14.74 h IndicVoices public set as v0.1 (4,669 segments, `data/public_for_gpu.jsonl`, computed), mixed in at about 20% per batch.
  - FLEURS is used for dev only (150 per language in CTC and RNNT, `FIXES.md` round 3, fix f).
- **Caution on `out/data_hours.json`.** It says 103.38 h and 1,380 train / 172 dev consults. That is the pre-alignment preparation output (`data/prep_report.json`: 94.55 h train, 8.84 h dev). The final trained-on numbers are the 71.2 h / 7.0 h above.

### 3.3 Labels
- **Teacher.** Saaras v4 segment text (transcribe or codemix).
- **Term labels.**
  - Source: Gemini 4 Hydrogen and Neon on the audio (Vertex batch, project clinical-infra), with Carbon as tiebreak when they disagree.
  - Term lists: the signed Pulse prescription of that consult (exact consult_uid join) plus canary decoys (`labelrun-v2-20261205/HOWTO.md`).
  - Scale of the labelling run: 1,561 consults, 11,722 label rows from this lane (`sttft-v3-20261205/data/labels_merge_report.json`). Train use after jury: 1,282 positive, 6,654 negative, 1,880 confirmed negative, 1,906 excluded (computed `labeler/labels.jsonl`).
  - Merged with earlier label sets: 22,475 rows over 2,972 consults and 1,732 distinct terms (computed `labels_v3/labels.jsonl`).
- **Clinical-term correction (Neon re-transcription of windows).**
  - 11,302 windows (34.68 h, 1,157 consults; 10,388 train, 914 dev; computed).
  - Decisions: 7,763 replace, 3,015 splice, 388 script-mismatch discards, 60 length-ratio discards, 18 canary discards, 58 kept as Saaras because Neon was missing or failed.
  - Result: 8,064 windows changed (25.17 h); 87,990 final clinical tokens, 21,121 added versus the teacher text, 2,352 of those from the real lexicon or candidates (`data/merge_report.json`, report).
  - 692 windows were seeded from v0.1's Neon output; 10,610 are new (`data/neon_seed_report.json`).
- **Prescription spelling hints.** Same rule as v0.1: PRE-consult history plus Even lexicon, never the same consult's prescription.
- **Human labels.** None found.

### 3.4 Filters (`data/prep_report.json`, report)
- Dropped before alignment:
  - 46,746 groups in total.
  - 2,968 foreign script.
  - 327 number unspellable.
  - 293 rate implausible.
  - 166 short (<1 s).
  - 7 over 20 s.
- Alignment gate: 9,997 further segments dropped (`out/align_report.json` `dropped_alignment_total`; 42,818 scored; 167 missing audio).
- Long consult splitting: 334 consults were long-split.
- Canary removal: 259 consults removed as canary hits at the index stage.
- Dedup: consults duplicated with an earlier pool are removed (301 in the v0.3 resolve, `v03-pool-20261206/data/resolve_report.json`).
- Consent, deleted and muted: **UNVERIFIED**.

### 3.5 Splits and leakage
- Dev is patient-level: train and dev patient overlap 0 (computed).
- **Dev rule.** Same `labelrun-v2-20261205/split.tsv` patient split as v0.1; **UNVERIFIED** for individual consults.
- Held-out and test: zero uid or patient overlap with the 600 held-out and the 176 test patients (computed).
- v0.1 relation: 381 of the 382 v0.1 consults are also in v0.2, and no v0.1 dev consult is in v0.2 train (computed).
- Room and wall-clock overlap: **UNVERIFIED** (not run for Indic).
- A Gemini and Opus refuter pass found no held-out leak at uid or patient level (`sttft-v3-20261205/FIXES.md` Round 3).

### 3.6 Clinical-term coverage
- 11,302 windows, with 11,107 `clin_token`, 523 `neon_yes` and 33 `jury_yes` kinds, and 758 distinct event terms (computed `data/windows.jsonl`).
- Train segments carrying a positive-labelled term: 368 train and 37 dev segments, 237 and 33 distinct terms (computed from `utts.jsonl`).
- Clinical slots: 15,552, of which 5,712 had the audio choose another form. Number slots: 19,647, 10,077 spoken in English (`out/align_report.json`).
- Corrections applied by the aligner: 40 replaced, 4 inserted (44 corrected segments).

### 3.7 Where it lives
t4 `~/oc/fable/sttft-v3-20261205/data/` (7.4 GB audio). Training VM copy: `~/oc/fable/gcp-evac-20261206/eta-ft-gpu5/sttft-v3-20261205` (evac copy of the GPU VM; logs and work only, not the full data). Neon labelling inputs and outputs: `gs://clinical-infra-eta-labels` (project clinical-infra). **UNVERIFIED:** current contents of that bucket and VM. Not in git.

## 4. v0.3: data build only (`v03-pool-20261206`)

### 4.1 Audio, period, rooms
- **Source.** ETA consult clips (R2 and t4), pool of previously unused labelled consults.
- **Period.** Train consults 2026-09-09 to 2026-11-04; dev consults 2026-09-10 to 2026-10-19 (computed). The end date 2026-11-04 matches the held-out cutoff, so all consults after it are absent.
- **Rooms.** Train spans 9 rooms with 130, 87, 68, 65, 46, 31, 28, 4, 2 consults. Dev spans 7 rooms with 15, 12, 7, 7, 4, 3, 3 (computed).

### 4.2 Size
Computed from `data/utts.jsonl`. This matches `out/data_hours.json` (total 27.85 h).

| Split | Consults | Patients | Segments | Hours |
|---|---|---|---|---|
| train | 461 | 422 | 10,017 | 24.22 |
| dev | 51 | 49 | 1,494 | 3.63 |

| Language | Train segs | Train h | Dev segs | Dev h |
|---|---|---|---|---|
| Hindi | 6,580 | 15.80 | 899 | 2.19 |
| Kannada | 3,048 | 7.43 | 553 | 1.34 |
| Telugu | 389 | 0.98 | 42 | 0.11 |

- **Segment length (s), min / median / p95 / max** (computed).

| Set | min | median | p95 | max |
|---|---|---|---|---|
| train | 1.00 | 6.92 | 19.22 | 20.0 |
| dev | 1.00 | 7.02 | 19.08 | 20.0 |

- **Alignment gate.** Not applied: this build stops at the segment manifests, so counts are pre-alignment, unlike v0.1 and v0.2.
- **Doctors.** UNVERIFIED.

### 4.3 Labels
- **Teacher.** Saaras v4 text.
- **Term labels.** Same labeller as v0.2 (Hydrogen and Neon, Carbon tiebreak), run set `vp`.
  - 658 consults, 5,525 rows, 1,159 distinct terms (computed).
  - Train use: 757 positive, 3,034 negative, 1,162 confirmed negative, 572 excluded (`data/labels_merge_report.json`, report).
- **Neon re-transcription.** **Not yet applied** in this tree. All 2,867 windows are `keep_saaras_neon_missing` and 0 changed (`data/merge_report.json`). The to-do list is `out/neon_todo_windows.tsv` (2,867 rows). **UNVERIFIED:** whether Neon was run later.
  - In v0.4, the Neon corrections applied to Indic windows come from the v0.2 decisions only (section 5.3).
- **Human labels.** None found.

### 4.4 Filters and the "clean" gate
- **Pool resolve** (`data/resolve_report.json`).
  - 879 consults are "clean".
  - 36 are excluded as test-split patients.
  - 293 are excluded as held-out: 90 by held-out patient, 174 mapped to a held-out consult, 29 by span overlap with a held-out consult.
  - 301 are duplicates of the v0.2 universe: 282 already in the v0.2 universe, 19 by span overlap with a v0.2 consult.
  - 102 are duplicates within the pool.
  - 3 have no patient key.
- **Prep drops** (`data/prep_report.json`).
  - 12,769 groups in total.
  - 1,048 foreign script.
  - 112 number unspellable.
  - 67 rate implausible.
  - 30 short.
  - 1 over 20 s.
  - 85 long-split consults.
- 46 canary-hit consults were removed at the index stage (`data/index_report.json`).
- 750 consults were admitted (`data/universe_report.json`): 673 train, 77 dev. 129 clean consults had empty text.
- In v0.4's rebuild, 510 clean v0.3 consults (28.7 h) were admitted and 10 non-clean utterances dropped (`unified-v04-20261206/data/report.json`).
- Consent, deleted and muted: **UNVERIFIED**.

### 4.5 Splits and leakage
- Train and dev patient overlap 0, uid overlap with the 600 held-out 0, patient overlap with the 594 held-out patients 0, with the 176 test patients 0 (computed).
- No v0.3 consult is in v0.2 (0 of 512, computed).
- Room and wall-clock overlap: **UNVERIFIED**.

### 4.6 Clinical-term coverage
- 2,867 windows (8.84 h, 352 consults): 2,739 `clin_token` and 287 `neon_yes`, 426 distinct event terms (computed `data/windows.jsonl`).
- Segments with clinical slots 2,917 (computed `utts.jsonl`; `prep_report.json` `kept_with_number_slots` 2,917). Segments carrying a positive labelled term: 256 (computed).
- Clinical slots 958 (`prep_report.json`).

### 4.7 Where it lives
t4 `~/oc/fable/v03-pool-20261206/data/` (2.0 GB audio). Not in git.

## 5. v0.4: unified model (`unified-v04-20261206`)

### 5.1 Audio, period, rooms
- **Sources.** Three inputs, merged into one manifest (`data/train.jsonl`, `data/dev.jsonl`, `scripts/build_data.py`):
  - the v0.2 utterance manifest (`src=v02`);
  - the v0.3 pool, clean consults only (`src=v03`);
  - the Whisper EN candidate windows (`src=whisperft`).
  - All audio is ETA consult clips.
- **Period** (computed by source and split, train and dev combined).
  - v02: 2026-09-09 to 2026-12-02.
  - v03: 2026-09-09 to 2026-11-04.
  - whisperft: 2026-09-09 to 2026-12-02.
- **Rooms.** 9 rooms in each train source. Dev spans 9 (v02), 8 (v03) and 8 (whisperft).

### 5.2 Size (computed, matches `data/report.json`)

| Language | Train windows | Train h | Dev windows | Dev h |
|---|---|---|---|---|
| Hindi | 17,078 | 59.0 | 1,338 | 5.0 |
| Kannada | 15,346 | 54.4 | 1,759 | 5.8 |
| Telugu | 2,800 | 9.5 | 272 | 0.8 |
| English | 35,423 | 151.4 | 1,931 | 8.2 |
| **Total** | **70,647** | **274.3** | **5,300** | **19.8** |

By source and split (computed):

| Source | Split | Windows | Hours | Consults | Patients |
|---|---|---|---|---|---|
| v02 | train | 27,386 | 95.38 | 1,386 | 1,041 |
| v02 | dev | 3,074 | 10.50 | 163 | 112 |
| v03 | train | 7,838 | 27.51 | 492 | 453 |
| v03 | dev | 295 | 1.19 | 18 | 16 |
| whisperft | train | 35,423 | 151.44 | 1,391 | 1,061 |
| whisperft | dev | 1,931 | 8.19 | 80 | 58 |

Totals (computed): 2,626 consults and 1,862 patients in train; 257 consults and 174 patients in dev. Doctors: **UNVERIFIED**.

- **Window length (s), min / median / p95 / max** (computed).

| Source | min | median | p95 | max |
|---|---|---|---|---|
| v02 Hindi | 1.0 | 11.12 | 27.86 | 30.0 |
| v02 Kannada | 1.0 | 12.22 | 28.0 | 30.0 |
| v02 Telugu | 1.0 | 10.61 | 27.62 | 30.0 |
| v03 Hindi | 1.0 | 12.0 | 27.56 | 30.0 |
| v03 Kannada | 1.0 | 12.1 | 27.86 | 30.0 |
| v03 Telugu | 1.1 | 11.66 | 27.34 | 29.76 |
| English (whisperft) | 1.39 | 14.76 | 29.38 | 30.4 |

- **Not alignment-filtered.** The v02 part (95.4 h) is close to v0.2's pre-alignment 94.55 h, not to its aligned 71.2 h. The v0.4 builder reads `utts.jsonl` directly (computed vs `sttft-v3-20261205/data/prep_report.json`). The English part is the Whisper candidate windows before the base-WER agreement filter: 35,423 windows (151.4 h) against 26,523 windows (136.6 h) in Whisper v0.1's final set.
- **Latin-script share** of windows (`data/report.json`): Kannada train 0.594, Telugu 0.607, Hindi 0.511, English 0.999. The non-English train mean is 0.555.

### 5.3 Labels
- **Indic text.**
  - Teacher: Saaras v4 text.
  - 3,951 Neon units from the v0.2 window decisions replaced the teacher text, changing 3,723 Indic windows.
  - Only decisions marked changed and final with `replace` or `splice` are used (`scripts/build_data.py`).
  - v0.3 windows get no Neon correction (section 4.3).
- **English text.** Saaras v4 English-tagged segments with Gemini term corrections, as in Whisper v0.1 (section 7), but without the WER-agreement filter.
  - Windows with a resolved clinical label: 332 of 37,354 windows (computed from the Whisper candidate files), 235 distinct canonical terms.
- **Human labels.** None found.

### 5.4 Filters (`data/report.json`, report; `scripts/build_data.py`)
- **Held-out and test exclusion.**
  - Held-out consults (600) and patients (594) excluded.
  - The 176 test-split patients are excluded as well.
  - Asserted with 0 remaining: held-out consults, held-out patients and test patients.
- **Unmapped patients.** Indic consults with no patient mapping are dropped (the v1 build dropped 1,042, `data/report_v1_leaky.json`).
- **v0.3 gate.** Only the pool's "clean" consults are kept.
- **English exclusions.** 3,140 English windows excluded for held-out or test patients; 201 windows dropped for missing audio.
- **Packing.** Utterances are packed into windows of at most 30 s, with gaps of at most 2.0 s.
- **Consent, deleted and muted.** **UNVERIFIED**.

### 5.5 Splits and known leakage
- **Dev rule.** Indic dev uses the `split.tsv` patient split; when a patient has no `split.tsv` entry, an md5 hash of the patient or consult key (2%) decides. English dev uses Whisper v0.1's md5 hash of the patient key (5%) (`scripts/build_data.py`, `scripts/is_dev`).
- **Within a language group** the split is patient-clean (computed): Indic dev patients 119, none also in Indic train; English dev patients 58, none in English train.
- **Cross-group leak (computed).** Across the whole unified set, 88 of the 174 dev patients and 98 of the 257 dev consults also appear in train. The two splitting rules put one consult's English windows in dev while its Indic windows are in train, or the reverse.
  - Effect: unified-model dev scores are optimistic for code-mixed audio. The held-out 600 is not affected (0 overlap).
- **Held-out wall-clock leak.** The v0.4 builder excludes by uid and patient only. The Whisper wall-clock leak (82 train windows, section 6.3) therefore remains in the v0.4 English part. The patch `whisperft-ctx-20261206/out/next_build/fix_exclude_leaky_windows.patch` was not applied to `build_data.py`. **UNVERIFIED:** how many v0.4 windows are affected.

### 5.6 Clinical-term coverage
- 332 English windows carry a resolved formulary label (235 distinct terms).
- 3,723 Indic windows were changed by Neon clinical-term re-transcription.
- Indic windows carrying a labelled formulary term: **UNVERIFIED** (the v0.4 manifest does not carry label fields).

### 5.7 Where it lives
t4 `~/oc/fable/unified-v04-20261206/data/` (`train.jsonl` 47 MB, `dev.jsonl` 3.7 MB, 13 GB in the directory). Windows reference the audio under the v0.2, v0.3 and Whisper data directories (no copy). VM copy: `gcp-evac-20261206/eta-ft-gpu6/unified-v04-20261206` (evac copy). Not in git.

## 5b. v0.5: Whisper large-v3 round B, prod build (`v05-20261206`, run `v05Bprod2`)

Source: `v05-20261206/recipe/manifests/full_prod_b2/report.json` (report, copied). Counts only; manifests, audio and hint lists are not in git.

- **Main rows / hours:** 89,651 / 346.11 h. By language (rows): {'te': 3330, 'kn': 18127, 'hi': 19413, 'en': 48781}. By origin (rows): {'v04': 66722, 'recover': 11631, 'pool': 5255, 'heldout_teacher': 6043}. Includes 6,043 held-out English windows with Saaras v4 teacher text (259 with terms): this is a PROD build, so it must not be scored on the old held-out.
- **Dev:** 3,534 rows / 13.19 h, 96 patients (patient-disjoint from train; 109 of 205 candidate dev patients overlapped train and were dropped). By language: {'kn': 1543, 'hi': 903, 'te': 248, 'en': 840}.
- **Synthetic (own file, sampled at a fixed fraction of training samples):** 63,332 rows / 104.47 h, languages {'te': 15856, 'hi': 15848, 'kn': 15846, 'en': 15782}.
- **Rows with terms (loss-weighted clinical spans):** main 877, by source {'v02': 126, 'whisperft': 203, 'pool': 289, 'heldout': 259}; dev 10.
- **Pool (label-scale v0.5 pool):** 12,769 rows in, 79 Tamil dropped, 58 dropped for no consult offset, 11,644 train / 988 dev rows before dedupe and filters.
- **Re-transcription patch (retx):** 338 rows patched.
- **Filters:** exclude-list drops main 164 / recover 174 / pool 151 rows; duplicate-audio drops main 7,240; room+time drops vs dev 51; recover rows with no patient key dropped 2,604 of 2,962; bad-label-likely drops 2,968.
- **Unique audio files:** 174,317.

Main hours by source and language:

| source | en | hi | kn | te |
|---|---|---|---|---|
| heldout | 26.86 | - | - | - |
| pool | 7.98 | 2.06 | 3.43 | 0.12 |
| recover | 18.09 | 10.9 | 12.51 | 2.59 |
| v02 | - | 36.51 | 40.05 | 7.72 |
| v03 | - | 17.56 | 8.67 | 0.92 |
| whisperft | 150.15 | - | - | - |

Recipe: init = v0.4 whisper best (J2, step 3528), 4000 steps, `--synth-frac 0.15 --span-w 2.0`; run code in `v05-whisper/`. Labels are Saaras v4 text (teacher), with the retx patch for term rows. The scored twin is the EVAL build (`full_eval_b`, held-out excluded): main 82,142 rows / 315.62 h, dev 3,535 rows / 96 patients, per `v05-whisper/.bc/RUN-ME-ROUNDB.md` (round B manifests UPDATE 4:30). The shipped weights (MODELS.md, v0.5) are the prod build; the published scores are from the eval build.
Known leakage: 18 pool rows share boundary audio with 8 fresh v0.6 consults (in the round B training data); report v0.6 numbers only on the 89 untouched consults. Held-out 600 is unaffected in the eval build.
Where it lives: t4 `~/oc/fable/v05-20261206/recipe/manifests/full_prod_b2/` (not in git).


## 5c. Round C0 (`v06Ceval` / `v06Cprod`, manifest `full_prod_c2`; training in progress)

Source: `v05-20261206/recipe/manifests/full_prod_c2/report.json` (report, copied). Counts only; manifests, audio and hint lists are not in git.

- **Main rows / hours:** 89,633 / 346.07 h. By language (rows): {'te': 3330, 'kn': 18123, 'hi': 19408, 'en': 48772}. By origin (rows): {'v04': 66722, 'recover': 11631, 'pool': 5237, 'heldout_teacher': 6043}. Includes 6,043 held-out English windows with Saaras v4 teacher text (259 with terms): this is a PROD build, so it must not be scored on the old held-out.
- **Dev:** 3,534 rows / 13.19 h, 96 patients (patient-disjoint from train; 109 of 205 candidate dev patients overlapped train and were dropped). By language: {'kn': 1543, 'hi': 903, 'te': 248, 'en': 840}.
- **Synthetic (own file, sampled at a fixed fraction of training samples):** 63,332 rows / 104.47 h, languages {'te': 15856, 'hi': 15848, 'kn': 15846, 'en': 15782}.
- **Rows with terms (loss-weighted clinical spans):** main 876, by source {'v02': 126, 'whisperft': 203, 'pool': 288, 'heldout': 259}; dev 10.
- **Pool (label-scale v0.5 pool):** 12,769 rows in, 79 Tamil dropped, 58 dropped for no consult offset, 11,644 train / 988 dev rows before dedupe and filters.
- **Re-transcription patch (retx):** 338 rows patched.
- **Filters:** exclude-list drops main 164 / recover 174 / pool 151 rows; duplicate-audio drops main 7,240; room+time drops vs dev 51; recover rows with no patient key dropped 2,604 of 2,962; bad-label-likely drops 2,968.
- **Unique audio files:** 174,299.

Main hours by source and language:

| source | en | hi | kn | te |
|---|---|---|---|---|
| heldout | 26.86 | - | - | - |
| pool | 7.96 | 2.05 | 3.42 | 0.12 |
| recover | 18.09 | 10.9 | 12.51 | 2.59 |
| v02 | - | 36.51 | 40.05 | 7.72 |
| v03 | - | 17.56 | 8.67 | 0.92 |
| whisperft | 150.15 | - | - | - |

- **External Kannada stream (`ext.jsonl`, capped at 15% of samples):** 61,135 rows / 93.92 h, by set and language {'karya_kn|kn': 6663, 'spring_inx_kn|kn': 54472}; audio missing on t4: 0. Licences: `external-data/raw/LICENSES.md` (karya_kn licence UNKNOWN).
- **Round C changes vs round B:** 18 of 18 listed fresh-overlap pool ids dropped; synthetic fraction 0.05 (was 0.15); doctor hint prompts on 50% of rows (10% of those with a wrong doctor's list); relabel records merged: 0 (the Gemini relabel had not landed when c2 was built, so labels are still round B labels).
- **Open gates (UNVERIFIED):** bucket-chunk fresh protection not implemented; final.py leak checks not rerun on c2. See `v06-roundC/.bc/ROUNDC-READY.md`.
- The eval twin `full_eval_c2`: main 83,302 rows / 317.98 h, dev 3,533 rows, 617 term rows (from ROUNDC-READY, copied from its report.json).
Where it lives: t4 `~/oc/fable/v05-20261206/recipe/manifests/full_prod_c2/` (not in git).


## 6. Held-out and evaluation data

### 6.1 The held-out 600 (`nextevent-v2-20261205`)
- **Definition** (`REPORT.md` Part A, frozen 2026-12-04). Consult start on or before 2026-11-04, at least 2 minutes, non-draft Pulse Rx linked by exact consult_uid with at least one T0 item.
  - The 300 v1 consults and patients are kept; 300 more are added by the same seeded greedy patient sampler (seed 20261205).
  - Strata: Rx doctor (sqrt quotas), Saaras dominant language, and kx_pre (the patient has dated KX history before the consult).
  - Selection is by patient, and all 594 patients are excluded from training (`heldout_patients600.txt`).
- **Size** (computed from `heldout600.tsv`; matches `REPORT.md`).
  - 600 consults, 594 patients, 24 distinct doctors, 7 rooms (123, 113, 86, 84, 78, 75, 41 consults per room).
  - Consult dates 2026-09-09 to 2026-11-04. 107.1 consult hours (minutes column: median 8.6 min, p95 24.3 min, max 76.6 min).
  - Dominant Saaras language: 162 en, 116 kn, 84 hi, 20 te, 5 ml, 2 ta, 2 bn, 1 gu, and 208 with no Saaras track.
  - Saaras mode: 363 transcribe, 29 codemix, 208 none.
  - 392 consults have a Saaras track; 262 are kx_pre.
- **Truth.** The signed Pulse prescription of each consult (drug, test, procedure, referral, admission). No human transcript exists for the held-out audio.
- **Uses.**
  - v0.1 and v0.2 evaluation: T0 plan recovery and NES (`sttft-v2-20261205/evalrun/results_v2.md`: 600 consults; Mini-based engines on 572).
  - Term metrics: `heldout-labels-20261205` holds Gemini term labels for the held-out set.
    - consults.tsv: 518 consults (501 complete), sets ho1 (361) and ho2 (157), 375 patients, 92.5 audio minutes.
    - labels.jsonl: 4,782 rows (2,337 negative, 1,234 confirmed negative, 609 positive, 602 excluded), 1,278 distinct terms (computed).
    - merged_labels.jsonl: 5,305 rows, 590 consults, 1,313 distinct terms (computed).
    - Of the 600 held-out consults, 518 were labelled in this set. **UNVERIFIED:** the remaining 82.

### 6.2 Whisper English held-out (`whisperft-20261206/data/heldout_eval.jsonl`)
- 6,043 English windows from 259 consults (259 patients), 26.86 h, 2026-09-09 to 2026-11-04 over 7 rooms (computed; `data/heldout_eval_report.json`).
- 579 of the 600 held-out consults have a Saaras track, 125 English consults have Mini output (11.84 h), and 285 positive clinical terms sit in the English windows (report).
- Reference text is the Saaras v4 English text. It is a teacher, not a human reference.

### 6.3 Known leakage in the Whisper evaluation (the "81 windows")
The refuter report is `whisperft-ctx-20261206/out/refute/lb-refute-data/REPORT.md`. By uid and patient there is no leak. By audio there is:
- The leak: same-room recordings whose consult boundaries overlap in wall-clock time, with different patient keys, so the uid and patient exclusion misses them.
- 80 same-room time-overlap pairs between held-out and train or dev consults. 10 overlap by more than 50% of the shorter recording, 8 by more than 90%.
- **81 of the 6,043 held-out English windows** (20 of 259 consults, 45 with Mini outputs) have more than 50% of their audio inside a train window.
- **82 train windows** (21 consults) lie more than 50% inside a held-out consult. 76 of the 82 have at least 50% of their 4-grams in the held-out text (50 have at least 80%), against 6 of 290 random train windows.
- **How scores are reported.**
  - With the leak: 6,043 windows, `whisperft-ctx-20261206/out/ctx_results.md`. Fine-tuned no-prompt WER 0.207, tm2 recall 0.622.
  - Without it: 5,962 windows, `out/ctx_results_excl81.md`. Same system WER 0.208, tm2 recall 0.609.
  - Both are given in the Lever A results. Whisper v0.1's own table (`whisperft-20261206/out/heldout_results.md`) is the with-leak version only.
- **Indic models.** **UNVERIFIED** (section 2.5).

### 6.4 Dev sets
| Model | Dev | Source |
|---|---|---|
| v0.1 | 801 segments, 1.79 h, 46 consults (7 Telugu) | section 2.2 |
| v0.2 | 3,075 segments, 6.98 h, 170 consults | section 3.2 |
| v0.3 | 1,494 segments, 3.63 h, 51 consults (not a trained model) | section 4.2 |
| v0.4 | 5,300 windows, 19.8 h (257 consults) | section 5.2 |
| Whisper EN v0.1 | 1,631 windows, 7.93 h, 82 consults, 60 patients | section 7.2 |

## 7. Whisper EN v0.1 (`whisperft-20261206`) and levers (`whisperft-ctx-20261206`)

### 7.1 Audio, period, rooms
- **Source.**
  - Consult clips (R2 and t4 local), cut to 16 kHz mono WAV windows (`scripts/cut_audio.py`).
  - Teacher text comes from three Saaras v4 track sources:
    - `reb` (room-recorder tracks): 19,278 train windows;
    - `fill` (Saaras fill transcripts): 4,867;
    - `pool` (clean pool transcripts): 2,378 (computed).
- **Period.** Train 2026-09-09 to 2026-12-02; dev 2026-09-16 to 2026-12-01. Rooms: 9 for train (consults per room 480, 285, 217, 209, 78, 70, 65, 59, 7; sums to 1,470) and 8 for dev (24, 20, 11, 7, 7, 7, 4, 2; sums to 82) (computed from `data/train_final.jsonl` and `dev_final.jsonl`).

### 7.2 Size (`data/final_report.json`, report; matches computed)

| Split | Windows kept | Hours kept | Consults | Patients |
|---|---|---|---|---|
| train | 26,523 (of 38,518) | 136.62 (of 163.97) | 1,470 | 1,116 |
| dev | 1,631 (of 2,061) | 7.93 (of 8.65) | 82 | 60 |

- **Window length (s) min / median / p95 / max** (computed): train 1.39 / 20.96 / 29.54 / 30.4; dev 1.44 / 19.18 / 29.54 / 30.4.
- **English share.** The median English fraction of speech per window's consult is 0.98 (minimum 0.47). 12,452 train windows are code-mixed mode and 14,071 are transcribe mode (computed).
- **Language mix.** English only (windows from English-tagged Saaras segments).
- **Doctors.** UNVERIFIED.

### 7.3 Labels
- **Teacher.** Saaras v4 English-tagged segments only (`scripts/build_data.py` docstring).
- **Clinical-term correction.** Gemini 4 labels (Hydrogen, Neon, Carbon tiebreak) of complete consults. The label source priority is `en1` relabel over v3 over v2.
  - Per-window label source in the final train set: v3 13,449 windows, en1 1,993, none 11,081 (computed).
  - The `en1` labelling run covered 140 consults, 139 complete, 1,035 rows, 436 distinct terms, 122 positive (computed `labelfix/consults.tsv`, `labelfix/labels.jsonl`).
  - Build statuses: 183 already correct, 112 heard-in-text kept, 17 replaced heard with canonical, 65 replaced term span (`data/build_report.json`).
  - 252 labels unresolved (ignored), and 379 windows dropped because a strictly in-window label was unresolved.
- **Prescription hints.** None are used in Whisper v0.1 training. Lever A tests PRE-consult history terms as a decode-time prompt only (`whisperft-ctx-20261206/.bc/BRIEF.md`).
- **Human labels.** None found.

### 7.4 Filters (`data/build_report.json` and `data/final_report.json`, report)
- **Candidates.**
  - 3,756 consults with a teacher track, minus 579 held-out uids, 108 held-out patients and 215 with an unknown patient, leaving 2,854 (`excl_*` counters).
  - 1,057 pool consults skipped as not clean.
  - 2 consults without an audio clip.
- **Windows.** 55,056 raw windows.
  - Dropped: 6,210 tainted (overlapped by a non-English segment over 0.3 s), 5,449 shorter than 1 s, 2,410 under 3 words, 29 at an implausible rate (below 0.4 or above 6.5 words per s).
  - The window cap is 29.5 s plus 0.2 s padding each side.
- **Base-agreement filter** (`scripts/make_final.py`). Windows are dropped when the base Whisper turbo decode disagrees with the teacher by WER above 0.6 (English-dominant), 0.35 (mixed, English fraction below 0.85), 0.9 (windows with a clinical label), or 0.8 for dev.
  - Dropped from train: 4,718 dominant, 7,156 mixed, 25 empty hypotheses, 85 without decode or audio, 11 empty references.
- **Language ID.** Only English-tagged Saaras segments form windows. A window touched by a non-English segment is dropped as tainted.
- **Consent, deleted and muted.** **UNVERIFIED**.

### 7.5 Splits
- **Dev.** 5% of patients by hash (`md5(patient_key|whisperft-v01) % 100 < 5`): 60 dev patients, none in train (computed by the refuter).
- **Held-out.** Excluded by uid (579) and patient (108) with an assert (`heldout_assert` passed). Zero overlap re-checked independently by the refuter (`counts.json`).
- **Wall-clock leak.** See section 6.3.
- **Test-split patients.** Unlike the Indic builds, Whisper v0.1 does not exclude the 176 `split.tsv` test patients: 78 test-split patients are in train and 3 in dev (computed). Whether that split is a reserved test set for English is **UNVERIFIED**.

### 7.6 Clinical-term coverage
- 309 train windows carry a resolved clinical label, and 19 dev windows do. 218 distinct canonical terms in train (computed; `final_report.json` `windows_with_clinical_labels` 309 and 19).
- **Lever B** (`whisperft-ctx-20261206/out/lever_b/run/train.log`, `lb-refute-data/REPORT.md`): 290 of 26,523 train windows contain a matched labelled term, which is 3.2% of samples after oversampling. They are oversampled 3×, giving 27,103 samples per epoch, with loss weight 3× on 1,277 tokens in term spans. Label type counts at the span level: drug 228, test 67, dx 48, proc 3, with a 93.1% match rate.
- **Evaluation positives.** 285 positive clinical terms by the old scorer and 325 by the improved matcher in the 6,043 English held-out windows (`whisperft-ctx-20261206/out/ctx_results.md`).

### 7.7 Where it lives
t4 `~/oc/fable/whisperft-20261206/data/` (`audio` 19 GB, `train_final.jsonl` 43 MB). Lever outputs in `whisperft-ctx-20261206/out`. Lever B ran on a GPU VM (gpu7, copied back under `out/gpu7_pull`). Not in git.

## 8. Where the data lives

| What | Location | In git? |
|---|---|---|
| Source audio (all versions) | t4 `~/eta-data/consult/clips/<date>/<room>/<consult>/consult.flac`, with R2 mirror `consult-clips/...` (`ea:eta-audio/consult-clips`) | No |
| Saaras v4 tracks (Whisper build) | t4 `~/eta-data/reb/<date>/<room>/_consults/...` | No |
| Prod-scribe bucket mirror | gs://even-prod-scribe-clips (project even-prod), mirrored nightly to t4 `~/eta-data/prod-scribe-clips` | No |
| Cut training audio v0.1 / v0.2 / v0.3 / Whisper | t4 `~/oc/fable/{sttft-v2-20261205,sttft-v3-20261205,v03-pool-20261206,whisperft-20261206}/data/audio` (1.7, 7.4, 2.0, 19 GB) | No |
| Manifests (jsonl) | each version's `data/*.jsonl` | No |
| v0.4 unified manifests | t4 `~/oc/fable/unified-v04-20261206/data` | No |
| Label audio and Gemini batch I/O | gs://clinical-infra-eta-labels (project clinical-infra) | No |
| VM evac copies | t4 `~/oc/fable/gcp-evac-20261206/eta-ft-gpu5` (v0.2), `eta-ft-gpu6` (v0.4), `eta-ft-gpu7` (Whisper Lever B) | No |

This document carries counts only. Manifests, audio and labels must never be committed to `even-opd-stt`.

## 9. One-table overview

| Version | Train consults / patients | Train segs or windows | Train h (hi / kn / te / en) | Dev | Period (train) | Rooms | Teacher | Clinical correction | Held-out handling |
|---|---|---|---|---|---|---|---|---|---|
| v0.1 CTC | 336 / 285 | 6,837 | 16.2 (7.7 / 6.8 / 1.7 / 0) | 801 segs, 1.8 h, 46 consults (Telugu 7 segs) | 2026-09-10 to 2026-12-02 | 8 | Saaras v4 | Neon on 729 windows (429 changed); 49 term labels | uid and patient excluded; no room-time check |
| v0.2 RNNT/CTC | 1,343 / 998 | 29,746 | 71.2 (32.0 / 32.3 / 6.9 / 0) | 3,075 segs, 7.0 h, 170 consults | 2026-09-09 to 2026-12-02 | 9 | Saaras v4 | Neon on 11,302 windows (8,064 changed); 22,475 label rows over 2,972 consults | uid, patient and test patients excluded; no room-time check |
| v0.3 (data only) | 461 / 422 | 10,017 (pre-alignment) | 24.2 (15.8 / 7.4 / 1.0 / 0) | 1,494 segs, 3.6 h, 51 consults | 2026-09-09 to 2026-11-04 | 9 | Saaras v4 | Neon not yet run (2,867 windows pending) | uid, patient and test excluded |
| v0.4 unified | 2,626 / 1,862 | 70,647 windows | 274.3 (59.0 / 54.4 / 9.5 / 151.4) | 5,300 windows, 19.8 h, 257 consults | 2026-09-09 to 2026-12-02 | 9 | Saaras v4 | Neon on 3,723 Indic windows (v0.2 decisions); 332 English windows with a resolved label | uid, patient and test excluded; dev not patient-clean across language groups |
| Whisper EN v0.1 | 1,470 / 1,116 | 26,523 | 136.6 (en) | 1,631 windows, 7.9 h, 82 consults | 2026-09-09 to 2026-12-02 | 9 | Saaras v4 (English segments) | Gemini labels on 309 windows (218 terms); base-WER agreement filter | uid and patient excluded; 81 held-out windows leak by room and time |
| Whisper Lever B | same data as Whisper EN v0.1 | 26,523 (290 clinical, 3× oversampled) | 136.6 (en) | 1,631 windows (same dev) | same | same | same | loss weight 3× on 1,277 term tokens | same leak; evaluated with and without the 81 windows |

Hindi, Kannada and Telugu hours in the v0.4 row are train only (computed above). The `v0.4` per-source rows are in section 5.2.

## 10. Gaps

1. **Telugu is thin.**
   - v0.1 has 1.7 h train and only 7 dev segments (0.01 h), so Telugu dev scores are not meaningful.
   - v0.2 has 6.85 h train and 248 dev segments (0.51 h). v0.4 has 9.5 h train and 272 dev windows (0.8 h).
   - The v0.3 pool added only 0.98 h of Telugu.
   - 20 of the 600 held-out consults have Telugu as the dominant language.
2. **No Tamil or Malayalam training data.** The held-out has 2 ta, 5 ml, 2 bn and 1 gu dominant consults, and the training manifests contain only en, hi, kn and te. The Whisper build keeps English only.
3. **Doctors per training set UNVERIFIED** for every version (no doctor field in any train or dev manifest). Only the held-out has 24 doctors.
4. **Hospital or site** is not recorded in the manifests (only OPD room slugs).
5. **Consent, deleted and muted filters** were not found in any builder (section 0).
6. **Room and wall-clock leakage** was measured only for the Whisper English set (81 evaluation windows, 82 train windows). It is **UNVERIFIED** for v0.1, v0.2, v0.3 and v0.4 Indic data. The v0.4 builder still excludes by uid and patient only.
7. **v0.4 dev is not patient-clean across language groups** (88 of 174 dev patients also in train, 98 consults, section 5.5). Use the held-out 600 for v0.4 comparisons.
8. **Whisper v0.1 trains on 78 test-split patients** (plus 3 in dev) that the Indic builds reserve.
9. **Teachers are Saaras v4 and Gemini.** There is no human transcript for training or held-out audio. Scores against the Saaras text measure agreement with a teacher.
10. **Held-out is time-limited:** its consults end 2026-11-04 while training consults run to 2026-12-02. It is patient-separated, not time-separated.
11. **v0.3 has no Neon correction.** Its 2,867 windows are listed in `v03-pool-20261206/out/neon_todo_windows.tsv`.
12. **Clinical coverage is small.** The labelled-term segments are 35 (v0.1), 368 (v0.2), 256 (v0.3) and 309 (Whisper train) windows or segments. The Neon rewrite covers more windows.
13. **Next data pool not built.** `v05-pool-20261206` holds only its brief; `clinical-lexicon-20261206` holds only a partial Pulse map (`out/PULSE-MAP.md`: Q1 to Q6 not run against the database, formulary counts UNVERIFIED).
14. **Public speech is outside the consult counts.** IndicVoices (14.74 h) in v0.1 and v0.2 only; its license is stated in a script docstring and not checked here.
15. **Two numbers to be careful with.** `sttft-v3-20261205/out/data_hours.json` (103.38 h) is pre-alignment; use `out/data_hours_final.json` (71.15 h). `v05-pool-20261206/.bc/BRIEF.md` quotes the v0.3 pool as "27.85 h from 461 consults", but 27.85 h is train and dev together (461 train plus 51 dev consults).
