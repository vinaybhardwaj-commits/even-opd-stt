# ROUNDC-READY (cb-v05-recipe-build, Sonnet 5.5, 7 Dec). Training NOT launched. All new code is in *_v06 copies; originals untouched.
## What exists
| item | file | gate result |
|---|---|---|
| trainer: prompted rows (--hints, --prompt_frac 0.5, --wrong_frac 0.1, <=120 prompt tokens, loss masked on prompt), ext stream (--ext_frac, hard cap 0.15), synth default 0.05 | scripts/train_v06.py, app even_stt_v06.py (app eta-stt-v06) | unit test 50 rows tests/test_v06_prompt.py: train prompt == decode prompt, mask, determinism OK (23 of 50 prompted, 2 wrong-doctor; over 3,000 rows 51% prompted, 11% of those wrong-doctor). Rows whose text would not fit the 448-position decoder with the prompt stay unprompted |
| patch gate (all flags off, full_eval_b, synth 0.15, same seed) | logs/v06smokeA.log vs logs/smokeB4.log (v05 trainer) | step 1/10/20/30/40 loss 0.5475/0.4560/0.3187/0.3693/0.2988 vs 0.5475/0.4555/0.3191/0.3706/0.2993: match within 0.0013. Dev WER at step 40 0.5561 vs 0.5473 (noise, 40 steps) |
| smoke, prompts on, relabel dir absent, 4xA100, 40 steps, full_eval_c2 | logs/v06smokeB.log | 0 READ_ERROR, no crash, prompted rows 126 of 320 rank-0 samples (own 114, wrong 12), 1.4 s/step, base dev WER 0.5296 (dev decode is unprompted) |
| decoder: loop guard (n-gram collapse) + compression-ratio fallback (>2.4, one retry at T 0.2), hints option, --max_new (default 220) | scripts/decode_consults_v06.py | --guard 0 output byte-identical to v05B decode on 2 consults (out/modal/eval_v06dec0). Guard on, 6 consults: 27,800 -> 25,850 chars, 19 retries, 9 kept (out/modal/eval_v06dec1). Full-set CER/tm2 with guard NOT run (UNVERIFIED; offline collapse gave CER all 0.666 -> 0.492, tm2 unchanged, debugB) |
| label merge: --relabel DIR (rxfix work/relabelC/*.jsonl|json, records {id,text,finish,ok}), optional --decodes {id,text} 3rd vote, Rx spelling correction | scripts/build_manifests_v06.py | unit test on 50 rows with a fake relabel dir: 50/50 as expected (20 same, 10 Gemini tie-win, 5 far-Gemini rejected, 5 Rx near-miss fixed, 5 three-way not Gemini, 5 no record). With the dir absent it no-ops (relabel_gemini_records 0 in both c2 builds) |
| manifests (18 fresh-overlap ids dropped, ext.jsonl) | manifests/full_eval_c2, full_prod_c2 (uploaded) | see below |
## Rules implemented (and two additions of mine)
- Merge: candidates = Gemini, current label, our decode if --decodes has the row (none exists for training windows today, so in practice 2 candidates and the tie goes to Gemini). Character-level Levenshtein, pick the candidate with the smallest sum of distances to the others.
- ADDED by me: a Gemini text is rejected (current kept, counted `gemini_rejected_far`) when length differs by >3x or char distance >70% of the longer text (hallucination / wrong-script guard).
- Rx correction: a Latin word (>=5 letters, corpus count <=20) that is a near-miss of a signed-Rx drug token of the same consult (>=6 letters; same first letter, length within 2, not a prefix/plural of it; edit distance 1, or 2 only for words >=8 letters with corpus count <=3) is replaced by the Rx spelling; the token is added to the row's `terms` (loss weight). This also runs on rows with no Gemini record (Rx data exists since 2026-08-15, 30,856 consults). On the real manifest it touches 79 replacements in 56 distinct pairs: mostly right (Sompras->Sompraz, Gaviskon->Gaviscon, Polibion->Polybion, Evlon->Evalon) but a few false positives remain (lozenges->lozengers, prebiotic->Probiotic, activate->Aptivate). Roughly 5% wrong by my eyeball of the top 30 pairs, UNVERIFIED. Switch off by passing no Rx csv (rxfix/work/sql/rxfix_meds_all.csv) or ask me for a --no_rx flag.
- Report counts per source/lang land in manifests/<name>/report.json under relabel_* keys (seen, picked_gemini/current/decode, text_changed, gemini_rejected_far, rx_replaced, rx_rows).
## Manifest numbers (relabel dir absent, so labels are still round B labels)
| | full_eval_c2 | full_prod_c2 |
|---|---|---|
| main rows / h | 83,302 / 317.98 | 89,633 / 346.07 |
| rows with terms (main) | 617 | 876 |
| dev rows | 3,533 | 3,534 |
| synth (own file, default 5% of samples) | 63,332 / 104.5 h | same |
| ext.jsonl (kn only: karya_kn 6,663 rows, spring_inx_kn 54,472 rows; eka_med skipped, karya_te is a zip, hi/te none) | 61,135 rows / 93.9 h | same |
| dropped | 18 fresh-overlap pool ids | same |
Source: manifests/*/report.json. Ext licence: spring_inx_kn CC BY 4.0 per site statement (card text to be read); karya_kn licence UNKNOWN (data-ext/raw/LICENSES.md). V should confirm karya before it is used for a model that ships.
## Open gates before launch
1. Ext audio is still uploading to the Volume (data-ext/raw/spring_inx_kn/audio, then karya_kn/media; log logs/upload_ext.log, ends with EXT_UPLOAD_DONE). Ext rows were NOT read on Modal (UNVERIFIED). Until then launch WITHOUT --ext-frac (the lines below without it). If EXT_UPLOAD_DONE shows, do a 40-step smoke with --ext-frac 0.15 first (the trainer aborts above 1% read failures).
2. Relabel not landed: when work/relabelC outputs exist rebuild with the lines under "Rebuild", upload, then use c3 in the run lines.
3. DATA-VERDICT-5 bucket-chunk fresh protection (room+time on bucket chunk intervals) is NOT implemented, only the 18 ids are dropped.
4. final.py leak checks not rerun on c2 manifests (UNVERIFIED).
## Rebuild after relabel lands (CPU, ~5 min each)
```
cd ~/oc/fable/v05-20261206/recipe; P=~/oc/fable/whisperft-20261206/venv/bin/python
$P -B scripts/build_manifests_v06.py --out manifests/full_eval_c3 --with_synth --relabel ~/oc/fable/v05-20261206/rxfix/work/relabelC
$P -B scripts/build_manifests_v06.py --out manifests/full_prod_c3 --prod --with_synth --relabel ~/oc/fable/v05-20261206/rxfix/work/relabelC
for n in full_eval_c3 full_prod_c3; do MODAL_PROFILE=${MODAL_PROFILE} ~/oc/fable/modal-20261206/venv/bin/modal volume put -f eta-stt-data manifests/$n /home/oc/fable/v05-20261206/recipe/manifests/$n; done
```
## Launch lines (4xA100-80GB, 4000 steps ~1.6 h at 1.4 s/step measured on 40-step smokes, UNVERIFIED over the full run; worst case per link 2.5 h x 10.76 x 1.25 = $33.63, two links $67.25 per build, eval + prod both = $134.5 worst case, actual about 2 x $15)
Init: J2 whisper best /home/eta/oc/fable/unified-v04-20261206/work/whisper/best (same as rounds A and B; v05B best not used as init because of its Latin-loop drift, UNVERIFIED which is better).
```
cd ~/oc/fable/v05-20261206/recipe; export MODAL_PROFILE=${MODAL_PROFILE} ETA_GPU=A100-80GB:4 ETA_MAX_S=9000
INIT=/home/eta/oc/fable/unified-v04-20261206/work/whisper/best; HP=/home/eta/oc/fable/v05-20261206/recipe/hints/hints_train.jsonl; G=~/oc/fable/modal-20261206/guard/mrun.sh
# EVAL build (scored; held-out excluded). add  --ext-frac 0.15  only after gate 1. Use full_eval_c3 once the relabel is merged.
$G v06Ceval-train-1 A100-80GB:4 2.5 even_stt_v06.py --job train --run v06Ceval --manifests full_eval_c2 --init $INIT --steps 4000 --eval-every 400 --hints $HP --prompt-frac 0.5 --wrong-frac 0.1 --synth-frac 0.05 --span-w 2.0 > logs/v06Ceval_1.log 2>&1
# link 2 only if work/v06Ceval/TRAIN_DONE is missing: same line, name v06Ceval-train-2
# PROD build (held-out added with teacher text, never scored on the old held-out):
$G v06Cprod-train-1 A100-80GB:4 2.5 even_stt_v06.py --job train --run v06Cprod --manifests full_prod_c2 --init $INIT --steps 4000 --eval-every 400 --hints $HP --prompt-frac 0.5 --wrong-frac 0.1 --synth-frac 0.05 --span-w 2.0 > logs/v06Cprod_1.log 2>&1
```
Eval of best/ (3 consult shards, guard on; the model is trained with prompts, so run BOTH decodes: plain, and with the doctor hints = hints_frozen). Worst case about $3.36 x 3 per decode set:
```
export ETA_GPU=A100-80GB ETA_MAX_S=3600; M=/home/eta/oc/fable/v05-20261206/recipe/work/v06Ceval/best; HF=/home/eta/oc/fable/v05-20261206/recipe/hints/hints_frozen.jsonl
for s in 0 1 2; do $G v06C-ev$s A100-80GB 1.0 even_stt_v06.py --job eval --model $M --tag v06Ceval_plain --parts consults --shard $s/3 --guard 1 > logs/v06C_ev$s.log 2>&1 & done; wait
for s in 0 1 2; do $G v06C-evh$s A100-80GB 1.0 even_stt_v06.py --job eval --model $M --tag v06Ceval_hints --parts consults --shard $s/3 --guard 1 --hints $HF > logs/v06C_evh$s.log 2>&1 & done; wait
```
(hints_frozen.jsonl is already on the Volume under recipe/hints/.) Score as before: scripts/score_v05.py <ft_tx> v06C then cer_by_lang.py. Smoke spend this task: about $2.5 (ledger v06C-*), under the $8 cap.

## UPDATE (after C0 launch): gates closed
- Ext smoke (logs/v06smokeExt.log, 4xA100, 40 steps, full_eval_c2, --ext-frac 0.15, prompts on): ext audio upload finished (spring_inx_kn + karya_kn on the Volume), 195 ext samples scheduled, READ_ERROR count in log shown below, no crash, 1.4 s/step, base dev WER 0.5288, step-40 dev WER 0.5434, cost $0.8. `--ext-frac 0.15` can be added to the launch lines. Karya licence still UNKNOWN.
- final.py on c2 manifests and DATA-VERDICT-5 bucket-chunk protection (scripts/bucket_fresh.py, scripts/build_manifests_v06c3.py): see ubus 7 Dec; c3 rebuild still to be done after relabelC lands.
READ_ERROR lines: 0
