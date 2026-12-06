# lb-refute-ops: Lever B ops review

Reviewer model: Claude Opus 5.5 (global.anthropic.claude-opus-5-5). Date 2026-12-06. Read-only on the builder's tree. On gpu7 I ran only read-only ssh commands (log tails, md5sum, an nvidia-smi query); nothing that used the GPU.

**Verdict: PASS-WITH-FIXES.** The live run is healthy: training is on CUDA, the held-out assert passed, and cost is INR 358 at 10:44. The rules are only partly met, though. Six defects need fixing before the pull and release steps run: F2, F3a, F6a, F6b, F7 and F8. F2 and F6b are in code paths that have not yet executed, so fixing them now still affects this run.

Note: I could not find the project doc STT-PIPELINE-RULES on t4 or on the Mini disk (`minidisk search` returned no matches). I checked against the six rules as the panel BRIEF lists them, plus the builder BRIEF's own rules.

Proposed fix: `fixes.patch` (diff of `orig/` against `fixed/`, i.e. copies; the builder's files are untouched). Every fixed copy passes `bash -n` and `py_compile`. I tested the decode-resume helper on a truncated file.

## Live state observed (10:39–10:44)
- `drive_b.sh` pid 12893 and `watchdog_b.sh` pid 15144 are alive. `drive_a_gpu.sh` pid 63590 is also driving the same VM (not in the review list, but it shares gpu7, `state_b/` and the watchdog).
- Training log on gpu7: "device cuda"; held-out assert passed (26523 train / 1631 dev windows); step 170/846.
- nvidia-smi: 97 % utilisation, 30.6 of 40 GB in use, **while Lever A's a0 decode runs on the same GPU**.
- `heldout_eval.jsonl` md5 is identical on t4 and gpu7 (0c7b0f59…).
- ssh warns "REMOTE HOST IDENTIFICATION HAS CHANGED" (stale known_hosts line 191 for the reused IP). `StrictHostKeyChecking=no` lets it continue.

## Findings by rule

### R1 Copies retry: FAIL
- **F1** `drive_b.sh:12` `gsync` is a single `rsync` with no retry loop and no `--timeout`. The same is true of `drive_a_gpu.sh:7`.
  - Ship (`:48-51`): one transient failure gives "ship failed" and exit 1, which fires the trap and stops the VM. The 40,528-wav ship took 30 min.
  - Pull (`:69-72`): one failure means exit 1 and a stopped VM with the model not yet on t4, so a person has to relaunch.
  - A hung rsync with no timeout blocks the driver indefinitely.
- **F1b** `drive_b.sh:41`: ensure_vm_up syncs the scripts with `>/dev/null 2>&1` and ignores the result. If the sync fails, the VM silently runs stale scripts after a restart.
- Fix: a 5-try backoff plus `--timeout=300` in `gsync`; fail closed on the script sync.

### R2 Exit trap must not stop the VM mid-run: FAIL
- **F2** `drive_b.sh:42`: the trap stops the VM on every exit before `gpu_released`, whatever the remote state. Exit paths that occur while a remote job is running:
  - `stopq` (`:8`, the documented "stop cleanly" STOP file) exits 0 and stops the VM. The trainer is killed and its own STOP path (`train_clin.py:225`, which finishes and saves best) is never used.
  - `ensure_vm_up` exits 4 after 15 min of failed ssh (`:39-40`) even though the VM may be fine, which kills training.
  - A manual restart of the driver (kill, then relaunch) fires the trap and stops the VM, killing training.
  - The watchdog (`watchdog_b.sh:12`) also stops the VM as soon as the driver pid is gone.
- Consequence: any driver interruption costs the full training progress, because training cannot resume (see F5).
- **F2b** `drive_b.sh:14`: there is no single-instance lock. A second `drive_b.sh` overwrites `driver.pid`, and both drivers launch, poll and stop the VM.
- **F2c** `drive_b.sh:73`: release stops the VM without checking `drive_a_gpu.sh`, which is still decoding on it. Lever A then exits 1 at `drive_a_gpu.sh:14` and loses whichever of a1, a2 or base_a1 is still running.
- Fix:
  - the trap leaves the VM running if any remote `b_*.pid` is alive, except on the hard cap (rc 3), and writes `state_b/DETACHED`;
  - with DETACHED set, the watchdog falls back to its idle rule;
  - STOP touches `work/runb/STOP` on the VM;
  - a `flock` on `driver.lock`;
  - release waits for `driver_a.pid`, with the cap still enforced.

### R3 GPU proven in use before training: PASS-WITH-FIXES
- Evidence this run is on the GPU: `GPU_ENV_OK … True NVIDIA A100-SXM4-40GB`, nvidia-smi before ship, "device cuda" in the train log, 97 % utilisation.
- **F3** `train_clin.py:34` silently falls back to CPU. `jobs_b.sh` has no CUDA assert, and the driver checks only `SMOKE_OK` (`drive_b.sh:63`), not the device. `drive_b.sh:53` greps any `GPU_ENV_OK` line in an append-only log, so a stale line passes.
  - Consequence: after a VM restart with a broken driver load, training would run on CPU unnoticed, billing A100 hours at roughly 1 % of the speed.
  - Fix: a CUDA assert at the top of `jobs_b.sh` (JOB_FAIL rc 9); the smoke check also requires "device cuda"; the env check requires ` True NVIDIA` on the last line.
- **F3a (live, important)** `drive_a_gpu.sh:8` starts Lever A decodes as soon as `env.done` exists, so they share the A100 with Lever B training.
  - Measured: 3.24 s/step became 4.40 s/step while a0 decoded, and the training ETA went from 37 to 50 min (logs/driver_b.log 10:39 against 10:43).
  - An out-of-memory error from the shared GPU would trigger `drive_b.sh:65`, which deletes `work/runb` and retrains at batch 8.
  - Fix: Lever A waits for `train.done`.

### R4 Cost cap INR 8,000 and its maths: PASS-WITH-FIXES
- The formula at `drive_b.sh:13` is (now − T0 − stopped_s)/3600 × 4.8 USD/h × 85. It reproduces the logged figures (48 min gives INR 326; logged INR 330).
- The cap gives about 19.6 VM-hours of headroom. My projection for the whole run (train, decode, pull) is about INR 1,300, so the cap itself is not at risk.
- Defects:
  - **F4a** `:13`: if the python call fails, `$(( ))` yields 0 and the cap check passes, i.e. the cap fails open. Fix: on error, print 999999.
  - **F4b**: the 600 GB pd-ssd disk is not counted. It costs roughly USD 0.2–0.25/h, about INR 18–22/h, and it keeps billing after "release", because the policy is stop, never delete.
    - A stopped gpu7 costs about INR 13–16k a month in disk alone, which exceeds the INR 8,000 cap within about 3 weeks.
    - Deleting or snapshotting the disk is a decision for the owner.
  - **F4c**: the rate of 4.8 USD/h is marked UNVERIFIED in the log, and USD_INR=85 is low. My patch uses 90 to leave margin.
  - **F4d**: the cap is checked only inside `rjob` polling. It is not checked during ship (30 min), env, pull, or a stuck ensure_vm_up. This is low risk at the current rates.
  - **F4e**: the GUARD at `:60` only touches the trainer's STOP file, so it has no effect during the held-out decode. Accepted, since the hard cap still exits.

### R5 Resume after a VM restart: PARTIAL / FAIL for training
- What works:
  - `rjob` (`:57-58`) detects a status other than RUNNING, restarts the VM, refreshes the IP in `gpu.env` (`:38`) and relaunches.
  - `launch_b.sh` is idempotent (finished, running or launched).
  - The step `.done` markers make the driver itself resumable.
- **F5a** `train_clin.py` has no checkpoint resume: no optimiser or step state is saved, and the `.pt` written alongside `best/` is weights only.
  - A VM restart mid-train re-runs training from step 0 into the same `work/runb`.
  - `best/`, `best.json` and the append-only `evals.jsonl` from the aborted run survive. If the new run has no guard-eligible eval, line 243 keeps the **stale best from the dead run**, and the pulled `evals.jsonl` mixes the two runs.
  - Fix in the driver: move `work/runb` aside before relaunching train (with `mv`, never `rm`).
- **F5b** `drive_b.sh:65`: the OOM path runs `rm -rf work/runb`. This is a hard delete, which the builder BRIEF forbids ("No hard deletes"), and it destroys the evidence. Fix: `mv` it to `runb.oom.<ts>`.
- **F5c** `decode_prompt.py:14`: on resume, `json.loads` runs over every line. A last line truncated by a VM stop crashes the resume (JOB_FAIL), and appending after a line with no newline would corrupt the file anyway.
  - Fix: drop bad lines and rewrite the file before appending. Tested: a 3-line file with a truncated third line gives ids [a, b] and a clean file.

### R6 Checkpoint pulled to t4 before release: PASS-WITH-FIXES
- The ordering is right: pull is marked done before `gpu_released`, and the VM is stopped, never deleted, so the disk keeps everything.
- **F6a** `drive_b.sh:71`: `cp work/runb/best/*.json work/runb/best_fp16/` misses **merges.txt**, which `tok.save_pretrained` writes and `WhisperTokenizer` needs (the v0.1 `hf_best_fp16` has it). Errors are hidden by `2>/dev/null; true`.
  - Consequence: `out/lever_b/model_best_fp16` will not load its tokenizer on t4. That is only discovered after the VM is released.
- **F6b** `:72`: nothing on t4 is verified before release: no sha, no load test.
- Fix:
  - copy `*.txt` as well, and assert merges.txt and model.safetensors are present;
  - compare the sha256 of the remote and t4 safetensors;
  - load the model, tokenizer and feature extractor on t4 (PULL_VERIFIED) before `mark pull`.

### Decode and score on the frozen 572 set: FAIL (scoring missing; set mismatch)
- **F7** `drive_b.sh` never runs `score_ctx.py` on `b_a0` and `b_a1`, although the builder BRIEF Task 3 requires it. `score_ctx.py` defaults to `ft_a0`, `ft_a1`, `ft_a2` and `base_a1`, so it ignores the Lever B files. As it stands, no Lever B result is ever produced.
  - Fix: a `score` step before release: `score_ctx.py ft_a0= ft_a1= b_a0= b_a1= --out out/lever_b/b_results`.
- **F8** `jobs_b.sh:10-11` decodes `data/heldout_eval.jsonl`: 6,043 English windows from **259 held-out consults**. All 259 are in heldout600 (asserted at `decode_prompt.py:11`).
  - I rebuilt the frozen 572 set (gemini-audit spec: prediction files for mini, mini_ctc_base and ft_v2_nohint, intersected with outcomes.jsonl). **246 of the 259 are in it and 13 are not.**
  - The set is the same one v0.1 was scored on, so Lever B against v0.1 is internally comparable. It is **not** the frozen 572 set, and it cannot be compared with the 572-set panel numbers.
  - Fix: also report Lever B results restricted to the 246 consults shared with the 572 set (needs a consult filter in `score_ctx.py`; not in the patch, because that file belongs to the builder and the model and data lanes).

## Minor
- Stale known_hosts entry for 34.146.34.63. With `StrictHostKeyChecking=no` the host key is effectively unauthenticated. Remove the stale line, or use `-o UserKnownHostsFile=$S/known_hosts`.
- `spend_b.jsonl` gets only a start row (INR 0) and a final row; there are no interim rows.

## Files
- `REPORT.md` (this file), `fixes.patch` (133 lines), `orig/` (pristine copies), `fixed/` (patched copies of drive_b, jobs_b, watchdog_b, drive_a_gpu and decode_prompt).
- To apply, the builder copies the files from `fixed/` into `scripts/` **between steps**. `drive_b.sh` is not hot-patchable, because bash reads scripts incrementally; never `cp` over the running file (same inode). Install by writing a new file and `mv` it into place. The safe moment is after the `train` step is marked done; with the F2 trap fix in place, a relaunch no longer stops the VM.
