# v0.2 refuter fixes (Opus refuter GO-WITH-FIXES), applied 2026-12-06 while the driver ran (s09 Neon jobs untouched, driver not restarted)
Editing rule used: stage scripts and env.sh were replaced by atomic `mv` of a patched copy, so the running s09 keeps its old inode. Backups of every changed file: /tmp/v02bak, /tmp/env.sh.bak_v02fix, /tmp/gpu_watchdog.sh.bak_v02fix.

| # | fix | where |
|---|-----|-------|
| V1 | Watchdog counts the newest mtime of t4 train_drive.log, t4 logs/ + out/ (depth 3), and VM logs/ work/ data/ out/ (depth 4). New scripts/hb_run.sh appends a heartbeat line every 240 s while the wrapped command lives; wrapped: s15 align (logs/hb_align.log), s18 decode (hb_decode.log), s19 package (hb_package.log), sweep_v3.sh train_ctc (hb_trainA.log), sweep_rnnt.sh train_rnnt (hb_trainB.log) | scripts/gpu_watchdog.sh (whole file), scripts/hb_run.sh, stages/s15_align.sh:4, s18_decode.sh:4,19, s19_package.sh:3, scripts/sweep_v3.sh:9, sweep_rnnt.sh:8 |
| V2 | decode and package build heads with load_base_heads(dev, a.heads) and iterate H.post.keys() (no ONNX files needed on the node); both refuse to run when --heads is missing (no silent base-heads fallback); packaged load_ft.py derives the languages from the rnnt_heads.ckpt keys; s14 ships the 22 joint_post_net ONNX files and checks the count | scripts/decode_v02.py:10,17; scripts/package_v02.py:11,17,29,59,67,85; stages/s14_ship_env.sh:19-20 |
| V3 | ensure_vm (start the VM if stopped, refresh the IP, start a watchdog if none is alive) runs first in s14 to s20; watchdog re-reads state/driver.pid every loop (90 s grace for a relaunch), writes state/watchdog.pid; s13 calls start_wd, which kills the old watchdog via the pidfile (checks /proc cmdline) and starts one with fd 9 closed so it never holds the driver lock; the pkill_wd stub is gone | stages/env.sh:12-30 (stopq75, wd_alive, stop_wd, start_wd, ensure_vm), stages/s13_gpu_up.sh:14, scripts/gpu_watchdog.sh |
| V4 | trainers stop on work/STOP too (dirname of --work), the file s16/s17 touch | scripts/train_ctc.py:144, scripts/train_rnnt.py:129 |
| V5 | INR 9,584 booked in spend.jsonl as label_gemini (labeler/spend.jsonl sums to 9,584.29, 4,891 rows, both sets SET DONE); s05 heredoc "50% of list" now "50%% of list" | spend.jsonl (04:25:08), stages/s05_labrun.sh |
| V6 | stopq inside stages replaced by stopq75 (exit 75, never marked done) | stages/s09_neon.sh:22, s16_ctc.sh:6, s17_rnnt.sh:6, env.sh:stopq75 |
| V7 | opt.zero_grad(set_to_none=True) at the start of each epoch | scripts/train_ctc.py:128, scripts/train_rnnt.py:113 |
| V8 | NOT done: align is GPU-batched with a CPU lattice step; sharding needs a merge step for align_scores, corrections, train/dev, so it is not trivial. The heartbeat (V1) makes the 45-minute align safe instead. | |

Known limits: the heartbeat proves the process is alive, not that it progresses (a hung python keeps heartbeating; the GPU spend guard of INR 30,000 still bounds it). The running s09 still has the old stopq (exit 0) until it is rerun; a STOP touched during this s09 run would mark it done. GPU_T0 keeps counting while a relaunch leaves the VM stopped, so the rental estimate can only over-count.

## Verification
- tests/test_vowel_signs.py: TEST PASS, new code 20/20, old regexes fail 19/20.
- scripts/rnnt_loss_test.py: RNNT_LOSS_OK (fast 210.8748 = nemo 210.8748, max dgrad 3.4e-06).
- Watchdog (compressed 1:90; idle limit 30 s stands for 45 min, WD_DRY, fake VM dir), work_wdtest/: A) 105 s run with a VM-side heartbeat only (no t4 writes), not stopped (3.5x the idle limit); B) 104 s run with only t4 logs/align.log writes (the streamed align output), not stopped; C) silent negative control, stopped at 31 s.
- V2 GPU-layout proof (work_gpulayout/: HOME empty, V3_W pointing at it, no ~/.cache/huggingface, no joint_post_net ONNX in data/base; post_langs() there returns [] = the old crash): decode_v02.py on one consult wrote CTC and RNNT json, both engines `indicconformer-ft-v02-*`, Kannada text; package_v02.py: 395 ONNX files, equivalence ok (encoder 6e-5, post nets 1.4e-4, real-audio CTC and RNNT identical on kn, hi, te), PACKAGE_DONE; packaged load_ft.py builds the heads from the ckpt keys (22 langs). Two earlier package attempts were SIGKILLed by t4 memory pressure (45 GB box, load 100), not by the code; the third passed.

# Round 3 (refuter + Gemini Carbon review; no held-out leak found), 2026-12-06 07:1x
Gate: state/HOLD_s15/s16/s17 plus a wait loop at the top of s15/s16/s17 (stage waits while the file exists; stopq75 honoured). s15 was held 07:14:17 to 07:18:14 (about 4 min, until (a) was shipped). Holds moved to state/released_HOLD_*, not deleted.
| id | fix | where |
|----|-----|-------|
| a | already_correct tests the RENDERED text and every slot native/english/alt form (new tests/test_align_already_correct.py: pass; old expression misses the slot form) | scripts/align_score.py (label loop, `_rend`/`_forms`) |
| b | last.pt saved AFTER best/best_ok/best_clin updates, with "best":best, "micro" | train_ctc.py:156, train_rnnt.py:139 |
| c | per-epoch seeded batch order (random.Random(1000+ep), random.seed(7000+ep) for the public mix); resume skips the micro-batches already consumed in epoch ep0 and sets micro to match; removed the old `continue` heuristic | train_ctc.py:117-131, train_rnnt.py:104-116 |
| d | NOT done (optional): trailing partial accumulation group still dropped; stepping it would push step past `total` and distort the LR schedule | |
| e | NOT done (optional): dev_clin.json is not rebuilt on the GPU after s15 | |
| f | RNNT FLEURS dev default was 100 per language, CTC 150: sweep_rnnt.sh now passes --fleurs_dev_per_lang 150 | scripts/sweep_rnnt.sh:11 |
| g | rnnt_best.pt = best_ok.pt whenever it exists (also after STOP/partial), else final.pt, else last.pt heads; work/rnnt_best.src records which | scripts/sweep_rnnt.sh (tail) |
| 4a | s22 runs the new PRIMARY report scripts/term_metrics_v02_tm2.py (tm2.py matcher imported read-only from termmetrics-v2-20261206, engines incl. v02_ctc and v02_rnnt, one consult set for all engines, paired vs saaras_fill / mini_ctc_base / ft_v2_nohint); term_metrics_v02.py stays as the secondary report. Smoke-tested on 15 consults with the v02 engines faked by the ctcbase transcripts (outputs parked in work_tm2test/) | stages/s22_eval.sh, scripts/term_metrics_v02_tm2.py |
| 4b | score_v02.py: ft_set is filtered on EVERY compared engine (ceiling, Mini included); a category with no true items is undefined (nan) for every engine in f1w and macrow, never 0 for one engine | scripts/score_v02.py ft_set, f1w, macrow |
Re-ship: scripts/ rsynced to eta-ft-gpu5, md5sum of all 77 *.py/*.sh compared in one ssh: identical. Tests rerun: vowel signs 20/20 (old 19/20 fail), RNNT loss test OK, new align test pass.
