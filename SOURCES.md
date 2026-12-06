# SOURCES

Source dirs are under `~/oc/fable/` on t4 (read-only; never modified). Copy method: `rsync` with a whitelist (*.py *.sh *.toml *.yaml *.yml *.cfg, prompt*.txt, requirements*.txt, and *.md for the core tracks; code only for label-scale/refute dirs), max 300 KB per file, excluding venv*, __pycache__, data/, work*/, stage/, logs/, out/, state*/, ext/, _to_delete/, tmp/, pylib/, audio/, *.bak*, *.log, *.jsonl, *.tsv, spend*.jsonl, token*.out, weights and audio. Script: `build/copy.sh` (kept outside the repo, in `~/oc/fable/stt-repo-20261206/build/`).
Hard-coded IPs were replaced: tailnet 100.x -> `${TAILNET_HOST}`, GCP VM 34.x/35.x -> `${GCP_VM_IP}`, `vinay@` (Asus) -> `${ASUS_USER}@${ASUS_HOST}`, Modal workspace name -> `${MODAL_WORKSPACE}`. Code still names secret FILES by path (e.g. `~/.claude/secrets/hf_token`, `~/.modal.toml`, a GCP service-account json path); no secret values are present (gitleaks 0).

## Map
| source dir | repo path | note |
|---|---|---|
| sttft-v2-20261205 | v01-indicconformer-ctc/ | v0.1; plus counts-only results in `results/` (term_metrics.md, sweep_result.json, pkg README) |
| sttft-20261205 | v01-indicconformer-ctc/sttft-v1-20261205/ | earlier v1 attempt, code only |
| sttft-v3-20261205 | v02-rnnt/ | v0.2; results/ = sweep_result.json, data_hours*.json |
| unified-v04-20261206 | v04-unified/ | scripts, cfg/*.json, lane-brief |
| whisperft-20261206 | whisper-en-v01/ | scripts, labelfix, results/ (heldout_results.md, TRAIN_SUMMARY.json, pkg README) |
| whisperft-ctx-20261206 | whisper-clinical-levers/ | scripts, tests, results/ (ctx_results*.md, refute REPORTs, counts) |
| termmetrics-v2-20261206 | eval/termmetrics-v2/ | tm2 code and tests |
| err-panel-20261206 | eval/err-panel-method/ | method code only (an.py, cls.py); err-*.md result files excluded |
| refute-* (5 dirs) | eval/refute/ | refutation code only |
| stt-ops-20261206 | ops/stt-ops/ | sentinel, eval VM up script |
| gcp-evac-20261206 | ops/gcp-evac/ | top-level *.sh only (eta-ft-gpu5/6 subtrees are duplicate copies of v0.2/v0.4 scripts, dropped) |
| status_all.py | ops/status_all.py | |
| modal-20261206 | modal/ | even_stt.py, patches, guard/*.py *.sh, upload scripts |
| norm-script-20261206 | normaliser/ | norm/, tests, results/NORM-RESULTS.md, _method.md |
| v03-pool-20261206, v05-pool-20261206, labelrun-20261205, labelrun-v2-20261205, labelbake-20261204, saarasv4-pool-20261205, saarasfill-20261205, heldout-labels-20261205, lexfix-20261206, jury-20261205, hint-20261204, nextevent-20261205, nextevent-v2-20261205, v02-scope-20261205, debug-onnx-20261205, medgemma2-20261206, gemini-audit-20261206, rxdiff-20261204 | label-scale/<dir>/ | code only (+ BRIEF.md for v05-pool and lexfix); their REPORT/RESULTS .md hold consult-level examples and were not copied |
| clinical-lexicon-20261206 | clinical-lexicon/ | lane-brief only (the lane produced SQL/map docs: out/PULSE-MAP.md, SQL-QUEUE.md, sql-results/*.md were NOT copied: they quote DB13 schemas, row counts and queries not reviewed for PHI) |

Lane briefs copied to `<track>/lane-brief/BRIEF.md`: stt-ops, modal, normaliser, clinical-lexicon, v05-pool, lexfix, v04-unified, whisper-clinical-levers.

## Counts-only results copied (checked: no uids, no transcript text)
- `sttft-v2-20261205/out/term_metrics.md` -> `v01-indicconformer-ctc/results`
- `sttft-v2-20261205/out/sweep_result.json` -> `v01-indicconformer-ctc/results`
- `sttft-v2-20261205/out/pkg/README.md` -> `v01-indicconformer-ctc/results`
- `sttft-v3-20261205/out/sweep_result.json` -> `v02-rnnt/results`
- `sttft-v3-20261205/out/data_hours_final.json` -> `v02-rnnt/results`
- `sttft-v3-20261205/out/data_hours.json` -> `v02-rnnt/results`
- `whisperft-20261206/out/heldout_results.md` -> `whisper-en-v01/results`
- `whisperft-20261206/out/pkg/README.md` -> `whisper-en-v01/results`
- `whisperft-20261206/out/run/TRAIN_SUMMARY.json` -> `whisper-en-v01/results`
- `whisperft-ctx-20261206/out/ctx_results.md` -> `whisper-clinical-levers/results`
- `whisperft-ctx-20261206/out/ctx_results_excl81.md` -> `whisper-clinical-levers/results`
- `whisperft-ctx-20261206/out/next_build/README.md` -> `whisper-clinical-levers/results`
- `whisperft-ctx-20261206/out/gpu7_pull/runb/TRAIN_SUMMARY.json` -> `whisper-clinical-levers/results`
- `whisperft-ctx-20261206/out/refute/lb-refute-data/REPORT.md` -> `whisper-clinical-levers/results`
- `whisperft-ctx-20261206/out/refute/lb-refute-data/counts.json` -> `whisper-clinical-levers/results`
- `whisperft-ctx-20261206/out/refute/lb-refute-ops/REPORT.md` -> `whisper-clinical-levers/results`
- `norm-script-20261206/out/NORM-RESULTS.md` -> `normaliser/results`
- `norm-script-20261206/out/_method.md` -> `normaliser/results`
Also in the tracks (copied by the md rule): v01 `evalrun/results_v2.md`, `extra/results_ftfill.md` (scores, no text); `eval/termmetrics-v2/term_metrics_v2.md`.
Removed after review (contain transcript text): `rnnt_idcheck.json`, `rnnt_equiv.json`.

## Other stt-related dirs under ~/oc/fable dated 20261204-20261206, with decision
- aws-gpu-20261206: only a venv, nothing to include.
- disk-20261206: du listing, not code.
- drugspan-20261204: empty.
- refute-v02-20261205: only a fakehome dir.
- stt17-20261202: older (2 Dec), outside the date window, excluded.
- *-/out, work, data, logs, state dirs everywhere: excluded by rule (results with transcripts, uids, hosts).
- Weights and checkpoints (*.pt, *.nemo, *.safetensors, *.bin, *.onnx): excluded; see MODELS.md.
- Not copied for PHI risk: `sttft-v2-20261205/out/examples_before_after.txt` (transcript examples), `unified-v04-20261206/state/dl_heldout.txt` (id list), `whisperft-ctx-20261206/out/refute/lb-refute-data/leaky_train_window_ids.txt` and `*_uids.json` (ids), `stt-ops-20261206/state/*` and `eval_vm.env` (VM IP), `gcp_env.sh` (service-account key path), `ALERTS.log`.

## Weights not listed in tools/weights_list.tsv (reason)
- smoke / loadcheck / pkgtest checkpoints: sttft-20261205/smoke_work*, sttft-v2-20261205/work_smoke, unified-v04-20261206/work_smoke_*, sttft-v3 work_pkgtest and work_gpulayout (packaging tests, not training outputs).
- sttft-20261205/data/base/base_ctc.pt and sttft-v3 data/base_rnnt_heads.pt: base model conversions of the public model.
- whisperft-20261206/out/hf_best_fp16 and out/ggml: duplicates (same size) of out/pkg/hf and out/pkg ggml files.
- whisperft-ctx-20261206/out/gpu7_pull/runb/best: partial pull (config files missing, odd size), superseded by out/lever_b/model_best_fp16.
- v0.2 lr3e-4 best_ok.pt: byte-identical to winner.pt (same sha256), listed once.
- GPU5 `work/lr1e-4/ckpt/best.pt` (136 MB) and `work/rnnt/ckpt/best_ok.pt` (duplicate of rnnt_best.pt): not listed.
- Public ONNX / silero VAD / Modal HF stage caches: public downloads.

## Known broken source
`label-scale/gemini-audit-20261206/partA_neon_v3.py` is truncated in the source dir itself (9,278 bytes, ends mid-string at line 204; SyntaxError). Kept as `partA_neon_v3.py.truncated` so py_compile passes; the working version is `partA_carbon_v1.py` / sibling scripts.

Refuter redactions (commit after 5d15fa7): clips-tree Firestore doc id -> `${CLIPS_DOC_ID}` (17 files); 5 consult uids in eval/refute and label-scale/jury test scripts -> `<consult_uid>`; Modal workspace id -> `${MODAL_WORKSPACE}`; one GCP VM IP in whisper-clinical-levers/results/REPORT.md -> `${GCP_VM_IP}`.
