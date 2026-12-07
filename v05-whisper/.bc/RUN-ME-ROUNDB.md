# RUN-ME round B (cb-v05-recipe-build, Sonnet 5.5, 7 Dec ~01:00 IST). Orchestrator launches after data-refute GO.
Init (verified): J2 whisper best = /home/eta/oc/fable/unified-v04-20261206/work/whisper/best (step 3528, dev WER 0.5262, J2 TRAIN_DONE step 4414). 3-consult decode on Modal identical to the J2 ft_tx (106 segments), logs/initcheckB.log, out/modal/eval_initcheckB. Not a hash check.
## Manifests (on the Volume, built 7 Dec 00:50; counts in manifests/full_{eval,prod}_b/report.json)
| | full_eval_b | full_prod_b |
|---|---|---|
| main rows / h | 78,312 / 305.25 | 84,643 / 333.33 (incl. 6,043 held-out windows) |
| synth (own file, 15% of samples) | 63,332 / 104.47 h (kn/hi/te/en only, schema check passed, none dropped) | same |
| dev | 3,589 rows, 102 patients | 3,590 rows, 102 patients |
| rows with terms | main 0, synth 63,332 | main 259, synth 63,332 |
Hours by source x lang (eval main): whisperft en 149.5; v02 hi 36.1 kn 39.7 te 7.7; v03 hi 17.5 kn 8.7 te 0.9; recover en 18.9 hi 11.0 kn 12.6 te 2.6. Synth: en 24.9 hi 25.6 kn 27.6 te 26.5.
NOT in this build: retx patch (rxfix/work/retx/full/patch.jsonl + RETX_DONE do not exist; hook applies merged rows when both exist, rebuild then, UNTESTED), pool labels (no manifest yet; `--pool` hook UNTESTED, pass the path and rebuild). Excluded uids (corrupt recover flacs, state/exclude_uids.txt): 5 consults, 338 rows. Held-out, fresh v0.6, room+time, patient-clean dev: same rules as round A (final.py not re-run on _b: UNVERIFIED, run it).
## Gates
- Every part read: NOT complete. Volume reads run at only 4 to 7 files/s, so two time-boxed jobs read 7,914 + 4,754 parts of 81,410 (random order in the second, 5.8%): 1 bad part (excluded), 0 bad in the random sample. The trainer skips unreadable samples (READ_ERROR + path) and aborts only above 1% per worker.
- Smoke on the exact eval manifest and init, 4xA100, 40 steps: see logs/smokeB.log (first manifest) and logs/smokeB2.log (rebuilt manifest, after the cut_flac read fix = trainer change). 1.35 s/step measured on 4 GPUs. Span rows 15% of samples (synth), BASE dev WER 0.532.
- Patch gate: sharded consult decode (new scripts/decode_consults_v05.py) = J2 decode on 4 consults, identical.
## Launch (4xA100-80GB; steps 4000 = 128k samples ~ 90 min at 1.35 s/step; worst case per link 2.5 h x 10.76 x 1.25 = $33.63, two links $67.25 <= 70)
```
cd ~/oc/fable/v05-20261206/recipe; export MODAL_PROFILE=${MODAL_PROFILE} ETA_GPU=A100-80GB:4 ETA_MAX_S=9000
INIT=/home/eta/oc/fable/unified-v04-20261206/work/whisper/best
~/oc/fable/modal-20261206/guard/mrun.sh v05B-eval-train-1 A100-80GB:4 2.5 even_stt_v05.py --job train --run v05Beval --manifests full_eval_b --init $INIT --steps 4000 --eval-every 400 --synth-frac 0.15 --span-w 2.0 > logs/v05Beval_1.log 2>&1
# link 2 only if work/v05Beval/TRAIN_DONE is missing: same command, name v05B-eval-train-2
# prod build (right after, or in parallel if the day cap allows): --run v05Bprod --manifests full_prod_b, names v05B-prod-train-1/2
```
Eval of best/ (eval build only, never score prod on the old held-out), 3 consult shards in parallel + windows/FLEURS (worst $3.36 x 3 + $1.68 = $11.8; the consult decode is ~10 s per consult per GPU, so ~35 min each):
```
export ETA_GPU=A100-80GB ETA_MAX_S=3600; M=/home/eta/oc/fable/v05-20261206/recipe/work/v05Beval/best
for s in 0 1 2; do ~/oc/fable/modal-20261206/guard/mrun.sh v05B-ev$s A100-80GB 1.0 even_stt_v05.py --job eval --model $M --tag v05Beval_best --parts consults --shard $s/3 > logs/v05B_ev$s.log 2>&1 & done
export ETA_MAX_S=1800; ~/oc/fable/modal-20261206/guard/mrun.sh v05B-evw A100-80GB 0.5 even_stt_v05.py --job eval --model $M --tag v05Beval_best --parts windows,fleurs > logs/v05B_evw.log 2>&1; wait
```
Score: volume get out/modal/eval_v05Beval_best, then (whisperft venv python) scripts/score_v05.py <ft_tx> v05B, scripts/cer_by_lang.py, scripts/score_windows.sh. Round A reference (best = final): tm2 0.483, Saaras 0.542, v04 whisper 0.521 (same 516 consults).
Wall time estimate: train ~1.7 h (UNVERIFIED over 4000 steps, smoke only 40), eval ~0.7 h.

## UPDATE 7 Dec 04:30 IST (supersedes the manifest table and gates above): retx + pool merged, pool audio on the Volume
- Manifests rebuilt (manifests/full_eval_b, full_prod_b, uploaded). full_eval_b: main 82,142 rows / 315.62 h (v04 66,442, recover 11,868, pool 3,832), dev 3,535 rows / 96 patients (pool_dev 275), synth 63,332 / 104.5 h. Rows with terms (eval main): 502 = v02 126 + whisperft 203 + pool 173 (retx patch applied: 338 rows); dev 10; synth 63,332. full_prod_b: main 88,475 / 343.71 h (adds 6,043 heldout_teacher), terms main 762 (259 held-out). Pool: `ta` rows dropped (79), pool dev consults go to dev only. Pool term rows lose ~112 of 285 to duplicate-audio dedupe (term rows kept first). Source: manifests/*/report.json.
- Pool audio uploaded to the Volume (256 consult dirs, same path as t4).
- GATE 100% read of retx+pool parts: CHECKED 4519 of 4519, BAD 0, timebox-skipped 0 (logs/check_poolB2.log, guard run v05-checkB2).
- GATE smoke (logs/smokeB4.log, run v05Bsmoke4, 4xA100, 40 steps on full_eval_b, init J2 best): 0 READ_ERROR, 1.4 s/step, BASE dev WER 0.5264, step-40 dev WER 0.5473 (40 steps, noise), span rows 15% of samples.
- Overall "every part read" is still partial for the older ~77k parts (random 4,754 sample + first 7,914: 1 bad, excluded); trainer skips unreadable samples and aborts above 1% per worker. final.py not rerun on _b manifests (UNVERIFIED).
- Launch lines above are unchanged (4000 steps ~1.6 h at 1.4 s/step, UNVERIFIED over the full run; link worst case $33.63, two links $67.25 <= 70).

## UPDATE 7 Dec ~05:30: DATA-VERDICT-4 defect 1 fixed -> full_prod_b2 (prod relaunch), full_eval_c (built, NOT launched)
Cause: pool rows are per-row flacs with part t0=0; dedupe and room+time placed them all at the consult start. Fix: scripts/pool_offsets.py re-derives consult offsets (same segmentation as build_pool_train.py, validated vs dur: 12,711 ok, 58 clipped rows dropped, none with terms) -> state/pool_offsets.json; roomtime.py uses them for src=pool.
full_prod_b2: main 89,651 rows / 346.11 h, pool 5,255 rows / 13.6 h, rows with terms 877 (v02 126, whisperft 203, pool 289 of 289 kept, heldout 259). full_eval_c: main 83,320 / 318.03 h, terms 618 (pool 289).
Gates: 100% read of pool+retx parts on full_prod_b2: 5,940 of 5,940, BAD 0 (logs/check_poolB3.log). Smoke 40 steps 4xA100 (logs/smokeB5.log): 0 READ_ERROR, base dev WER 0.5320, ~1.5 s/step.
Prod relaunch (run v05Bprod2; same recipe as the driver; kill the stopped v05Bprod run's leftovers are not reused):
  state/drive_roundB.sh takes RUN and MAN and names the run v05B$RUN, so:  state/drive_roundB.sh prod2 full_prod_b2   (run v05Bprod2, worst case $67.25 for 2 links)
