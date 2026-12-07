# even-opd-stt

Code and documentation for Even's own OPD (outpatient consult) speech-to-text models. PRIVATE repo.
**No data, audio, transcripts or weights are in git.** Weights are in R2 (see MODELS.md); data locations are in DATA.md.

## Versions

| name | base model | architecture | training data | held-out / dev scores (file) |
|---|---|---|---|---|
| v0.1 `indicconformer600m_consult_ft_v1` | ai4bharat/indic-conformer-600m-multilingual (MIT) | encoder + shared CTC head fine-tuned; RNNT heads untouched (CTC-only deploy) | Even consult audio, Saaras v4 teacher text, clinical spans from verified labels (about 1/4 of v0.2 audio) | clinical term recall 0.412 (ft nohint) / 0.382 (hint) vs 0.265 (base CTC) and 0.471 (Saaras v4), false insertion 0.072 vs 0.067 / 0.061: `v01-indicconformer-ctc/results/term_metrics.md` (31 consults, 34 positives). Plan-recovery T0 headline vs Saaras v4: `v01-indicconformer-ctc/evalrun/results_v2.md`, `extra/results_ftfill.md` (572-consult frozen eval) |
| v0.2 | same base, CTC fine-tuned from base + RNNT heads retrained on the frozen encoder | CTC + RNNT | 71.15 h train (hi 31.96, kn 32.33, te 6.85) / 6.98 h dev: `v02-rnnt/results/data_hours_final.json` | dev CER 0.376 (base) -> 0.255 (lr 3e-4 winner) / 0.259 (lr 1e-4); FLEURS-dev CER 0.029 -> 0.031: `v02-rnnt/results/sweep_result.json`. RNNT stopped at step 1776/1980, best dev RNNT CER 0.2514 (`modal/lane-brief/BRIEF.md`). Paired tables vs Saaras v4 (`results_v02.md`) were not on t4 at copy time |
| v0.3 | (data only) | - | pool 27.85 h from 461 consults (hi 15.8, kn 7.4, te 1.0) per `label-scale/v05-pool-20261206/lane-brief/BRIEF.md` | no model; code in `label-scale/v03-pool-20261206/` |
| v0.4 unified | CTC side: IndicConformer-600M + new Latin SentencePiece (768 pieces, `v04-unified/cfg/conformer_ext.json`); Whisper side: openai/whisper-large-v3 | unified multilingual head (en+Indic) | built by `v04-unified/scripts/build_data.py` (sizes not recorded in a results file) | Whisper side stopped near step 882/4414 on GCP evacuation; no held-out score recorded. CTC side load check was being fixed (`v04-unified/lane-brief/BRIEF.md`), not trained |
| Whisper EN v0.1 `whisper-large-v3-turbo-consult-en-v01` | openai/whisper-large-v3-turbo (MIT) | full fine-tune, bf16, lr 1e-5, 3 epochs | 26,523 windows, 136.62 h, 1470 consults / 1116 patients (dev 1,631 windows, 7.93 h) | held-out EN (6043 windows, 26.9 h, ref = Saaras v4 English): WER 0.3001 (base) -> 0.2076, clinical recall 0.496 -> 0.539; mini router 0.5658 WER: `whisper-en-v01/results/heldout_results.md`. Dev WER 0.2426 -> 0.1779, LibriSpeech guard ok: `whisper-en-v01/results/TRAIN_SUMMARY.json` |
| Whisper clinical Lever A (prompt/context) | v0.1 weights | decode-time context prompts a0/a1/a2, no weights | - | WER 0.207 / 0.209 / 0.216, tm2 recall 0.622 / 0.619 / 0.625: `whisper-clinical-levers/results/ctx_results.md` (also `ctx_results_excl81.md`) |
| Whisper clinical Lever B (clinical oversampling x3 + prompts) | v0.1 recipe, lr 5e-6, 1 epoch | full fine-tune | 290 of 26,523 windows oversampled 3x | WER 0.207, tm2 recall 0.628 (b_a0), paired delta vs v0.1 not significant: `whisper-clinical-levers/results/ctx_results.md`; audits in `results/REPORT.md` |
| v0.6 (round C1) `releases/v0.6/` | openai/whisper-large-v3, init = v0.4 whisper best (J2) | full fine-tune, 4,000 steps, doctor-hint prompts on 50% of rows, public Kannada stream, Gemini relabel merge | 345.9 h real consult audio + 93.9 h public Kannada (karya_kn, spring_inx_kn) + synthetic at 5% of samples (manifest full_prod_c3; counts in TRAINING-DATA.md 5c is the c2 precursor) | 7 Dec 2026. R2 `eta-cold/stt-models/v0.6/`, GCS `gs://clinical-infra-eta-models/even-stt-whisper-v06/`. Matches Saaras v4 on frozen 516 (SAcal 0.615 vs 0.617); December fresh 91: prod SAcal 0.537 vs 0.504, +3.3 pts not significant; fewer invented terms: `releases/v0.6/MODEL_CARD.md`. Karya licence unconfirmed |

Note on scores: all references are Saaras v4 text or signed-prescription term labels, not human transcripts. Read each results file's header before comparing numbers across rows.

## Layout
`v01-indicconformer-ctc/`, `v02-rnnt/`, `v04-unified/`, `whisper-en-v01/`, `whisper-clinical-levers/`, `eval/` (term metrics v2, error-panel method, refutation scripts), `ops/` (sentinel, status, GCP evacuation), `modal/` (Modal port and spend guard), `normaliser/`, `label-scale/` (label pipelines, v0.3 pool, v0.5 pool plan, Gemini labelers, jury, hints), `clinical-lexicon/`, `tools/`, `releases/v0.6/` (release card, decoder, checksums, fresh-set scorer, round C recipe copies), plus `v05-whisper/` (v0.5 recipe, release decoder and card, root-cause and bias studies), `v06-roundC/` (round C code: hint-prompt trainer and decoder, manifests builder), `rx-context/` (Gemini re-transcription and doctor hint lists: code and rulings), `external-data/` (public dataset survey, licences).
Each track folder keeps the source tree layout it had on t4 (`scripts/`, `stages/`, `tests/`, drive scripts). `lane-brief/BRIEF.md` files are the orchestrator's task briefs and hold the decisions.

## Reproduce
1. Data: rebuild from the sources in DATA.md (needs DB13, Firestore and bucket access; none is in this repo).
2. v0.1/v0.2: `scripts/gpu_env_setup.sh` builds the env (nemo_toolkit 2.2.1, torch 2.5.1 cu124); `v02-rnnt/train_drive_v3.sh` (stages in `v02-rnnt/stages/`) runs prepare -> cut -> align -> CTC sweep -> RNNT -> decode -> package -> eval. v0.1: `v01-indicconformer-ctc/train_drive_v2.sh`.
3. Whisper: `whisper-en-v01/scripts/drive.sh` (data, train, ggml export, held-out eval); Lever B: `whisper-clinical-levers/scripts/drive_b.sh`.
4. GPU on Modal: `modal/even_stt.py` plus `modal/guard/mrun.sh` (every run takes a spend-ledger reservation, `guard/watch.py` kills unreserved or over-cap apps).
5. Hard-coded hosts were replaced with `${T4_HOST}`-style placeholders (`${GCP_VM_IP}`, `${TAILNET_HOST}`, `${ASUS_HOST}`, `${ASUS_USER}`, `${MODAL_WORKSPACE}`); fill from your environment. Paths like `~/oc/fable/<tree>` are the t4 layout.

## Status (7 Dec 2026)

v0.5 (Whisper large-v3 fine-tune, round B) is released to GCS and R2 (MODELS.md) but is **not** a Saaras replacement: clinical term recall 0.509 vs 0.542 for Saaras v4, 3.3 pp below (paired CI -0.074 to +0.006, includes 0); drug recall 0.512 vs 0.558; Telugu unusable (FLEURS WER 0.84). A decode-side loop guard fixes the consult CER regression (0.666 to 0.492), and decode-time hint prompts hurt (`v05-whisper/`). Round C0 (hint-prompt training, 5% synthetic, external Kannada stream; `v06-roundC/`) is training; its data counts are in TRAINING-DATA.md section 5c.

## Weights
`MODELS.md` (generated by `tools/make_models_md.py`) lists every file with size, sha256 and `r2://eta-lab-results/stt-models/<version>/...`. Upload with `tools/r2_put_weights.py`; list in `tools/weights_list.tsv`; ledger `tools/weights_uploaded.tsv`.

## Training data

See [TRAINING-DATA.md](TRAINING-DATA.md): per-version audio source, dates, consult/patient counts, hours and segments per language, labels, filters, splits, known leakage, clinical-term coverage. Counts only; every number cites its source file. Weights: see [MODELS.md](MODELS.md) (R2 bucket eta-lab-results, prefix stt-models/).
