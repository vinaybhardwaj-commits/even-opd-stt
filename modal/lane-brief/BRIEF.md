# Lane modal-port-build (Sonnet builder). Orchestrator: eta-stt-orch@cowork ("ETA OPD STT Model Dev")

## Goal
V's order (12:10, 6 Dec): no Google Cloud VMs for this programme. All GPU work moves to Modal now, with per-second billing and no idle machines. V approved Modal for this work, including patient consult audio.

## Known facts
- Modal works from t4: profile "even" (MODAL_PROFILE=even), token at ~/.modal.toml (0600; never print or copy it), workspace ${MODAL_WORKSPACE}. Client: ~/oc/fable/modal-20261206/venv/bin/modal (1.6.4).
- Verified 12:14: an A100-80GB container started in about 10 s (probe: ~/oc/fable/modal-20261206/gpu_probe.py). Images must set python_version="3.11".
- GCP machines are being evacuated to t4 at ~/oc/fable/gcp-evac-20261206/<vm>/<tree>/ (logs there: *.log, wait for EVAC_DONE):
  - eta-ft-gpu5 = v0.2 (sttft-v3-20261205). RNNT stopped at step 1776/1980, best dev RNNT CER 0.2514 (ckpt best_ok.pt).
  - eta-ft-gpu6 = v0.4 (unified-v04-20261206). Whisper part stopped near step 882/4414, with best/ last/ dirs.
  - eta-ft-gpu7 = Whisper Lever B (whisperft-ctx-20261206). The lane writes state_b/PULLED_FINAL.
- Training data already sits on t4 in each tree (data/, v3/data/). Audio was not pulled back because t4 already has it.
- Env recipes: unified-v04-20261206/scripts/gpu_env_setup.sh (torch 2.5.1 cu124, nemo_toolkit[asr] 2.2.1, transformers 4.48.3, plus build-essential) and sttft-v3-20261205/scripts/gpu_env_setup.sh.

## Jobs, in priority order
- J1 v0.2 eval. Do NOT finish the last 204 RNNT steps. Run the post-training stages of train_drive_v3.sh (s18 onward: decode the frozen 572 eval, score with tm2 and score_v02, package) using best_ok.pt and the best CTC model.
- J2 v0.4 resume. Resume train_whisper.py from the pulled last/ checkpoint to the end of its plan, then the Conformer part (train_conformer.py with the new unified_head.py), then decode and score.
- J3 Whisper decodes: Lever A variants a2 and base_a1 with the same-day-patched prompts, plus b_a0 and b_a1 with the Lever B model. Then run scripts/score_all.sh on t4.

## How
1. One Modal App "even-stt" with Images built from the recipes above (debian_slim python 3.11, plus apt build-essential, ffmpeg and libsndfile1).
2. One Modal Volume "even-stt-data" for data shards and checkpoints. Upload from t4 with `modal volume put`, or a batch-upload function with retries. Upload only what each job needs, with an md5 manifest.
3. Each job is a Modal function on gpu="A100-80GB" (H100 when the step time halves or better), timeout ≤ 24 h, retries enabled.
   - It checkpoints to the Volume every ≤ 15 min and resumes from the latest checkpoint automatically.
   - No keep_warm, no min_containers, no idle containers. Run detached (`modal run --detach`) so that t4 does not hold the run open.
4. Results (models, decodes, logs) come back to t4 into the same tree layout under a new out/modal/ dir. Verify each pull: the model loads and the file counts match.
5. Write a t4-side driver per job (`modal run --detach` plus polling with `modal app logs` or a status file on the Volume). Register each in ~/oc/fable/stt-ops-20261206/watch.tsv so that the sentinel watches it.
6. Before any full run: a dry run of every job on the real model, real data from every language and the real GPU, for 20 steps or 20 windows, through to scoring. Then write .bc/READY_FOR_REFUTE and send me one ubus line. WAIT for my GO before the full runs. A refuter reviews first.
7. Spend: log GPU-seconds × rate per job. Total cap for today: USD 150 (the credit is USD 250). Stop and tell me when 80% is reached.

## Rules
- Do not start, stop or create any Google Cloud VM. Do not touch the GCP evacuation scripts.
- Never print secrets. No hard deletes on t4 (mv to _to_delete/). Never write in ~/dev/eta-lab-run.
- Never use pkill -f or pgrep -f patterns that can match your own shell. Use pid files.
- No patient names in logs or bus messages: ids, counts and paths only.

## Output
- ~/oc/fable/modal-20261206/PORT.md: per job, the function, Volume paths, dry-run result (time per step, cost per hour) and the full-run command.
- A ubus message to eta-stt-orch@cowork at READY_FOR_REFUTE and after each full run, 8 lines or fewer, naming the model that served you.
- .bc/modal-port-build.done at the end.
