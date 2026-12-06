# RULES (pipeline rules and eval freeze)

The project doc STT-EVAL-FREEZE-06DEC.md and a mirrored rules doc were NOT present on t4 (searched ~/oc/fable and ~/oc). These rules are written from the lane briefs (`*/lane-brief/BRIEF.md`), FIXES files and refutation reports in this repo. Treat as a working copy; the orchestrator's original governs.

## Pipeline rules
1. Held-out is frozen: 600 consults / 594 patients. Every training build excludes them by patient key AND consult uid and asserts it (`whisper-en-v01/scripts/build_data.py`, `v02-rnnt/scripts/prepare_data*.py`). Also exclude by room + wall-clock overlap (refutation lb-refute-data F1: 82 leaky windows, `whisper-clinical-levers/results/REPORT.md`).
2. Patient-disjoint dev; early stop on dev; a forgetting guard (FLEURS CER <= +10% of base for CTC; LibriSpeech WER <= 1.10x base for Whisper).
3. Compare like for like: the control for a CTC fine-tune is the base through the same CTC decode (`mini_ctc_base`), not the router's RNNT.
4. Scores are against Saaras v4 text or signed-prescription term labels; always report bootstrap CIs over consults (and patients for term recall).
5. Models are not deployed by builders; the orchestrator decides. No edits to live Mini caches; load a candidate as a second server instance.
6. Training trees are read-only to other lanes; never edit a tree whose driver is running. Atomic `mv` of patched copies for running stages.
7. Use pid files, never `pkill -f` / `pgrep -f` patterns that can match your own shell.
8. No hard deletes of files or VMs; ids, counts and paths only in messages; never patient names or transcript text in messages.
9. Spend: GPU work runs on Modal under the guard (`modal/guard`): day cap 150 USD, project cap 250 USD (`modal/guard/watch.py`), reservation in `ledger.tsv` before each run, deploys banned.
10. No data, audio, weights or secrets in git; secrets only by file name.

## Eval-freeze checksums (md5, computed 6 Dec 2026 on t4; files are not in this repo)
| file (t4) | md5 | rows |
|---|---|---|
| whisperft-20261206/data/heldout_eval.jsonl | 0c7b0f59fc59be2a74eee4a3e99fc8da | 6043 windows |
| nextevent-v2-20261205/heldout600.tsv | f290e65a3e4fba34ac1f226a25987628 | 600 consults (+header) |
| nextevent-v2-20261205/heldout_full.json | a430dd747a94c4bb6f5bdd3769952077 | |
| nextevent-v2-20261205/heldout_patients600.txt | 6376dd1f0d3bdf5de0a8cab9747e46b0 | 594 patients |
| heldout-labels-20261205/consults.tsv | b458b176d3eee2e7894ee3aa45ab9e3f | |

Frozen script checksums from `nextevent-v2-20261205/FROZEN.md5`: interpret_prompt.txt 03c927dd9ca90731db097da7c0d80ef1; norm_ev.py f6064343a0be1a835ea6e92d6d58b06e; run_interp_v2.py 3b4a5e8d45d1018549097d4e9bf6256b; score_v2.py ae89b819551c166f6d2ba11a35182a2c; step5_v2.py c6bbd19acfca26dd08748c73e1aa0bd9.
The 572-consult scoring set used by `v01-indicconformer-ctc/extra/score_ftfill.py` and `eval/termmetrics-v2/tm2.py` has its checksums in the STT-EVAL-FREEZE doc (not found; see ops/stt-ops/lane-brief/BRIEF.md task 2).
