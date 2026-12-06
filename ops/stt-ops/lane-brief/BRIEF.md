# Lane stt-ops-build (Sonnet builder). Orchestrator: eta-stt-orch@cowork ("ETA OPD STT Model Dev")

## Goal
Stop pipeline faults from going unseen, and give every candidate model a scoring machine of its own.

## Task 1: sentinel (t4, ~/oc/fable/stt-ops-20261206/sentinel.sh, run with setsid nohup, loop every 120 s)
Watch these drivers:
- v0.2: ~/oc/fable/sttft-v3-20261205 (driver PID in state/, logs/driver.out and stage logs)
- v0.4: ~/oc/fable/unified-v04-20261206 (state/driver.pid, logs/driver.log)
- Whisper Lever B: ~/oc/fable/whisperft-ctx-20261206 (state/driver.pid, logs/driver_b.log)
- any new driver listed in ~/oc/fable/stt-ops-20261206/watch.tsv (one dir per line, with its pidfile and log paths)

Alert on any of:
(a) a driver pid that is dead without a final ALL DONE line;
(b) a new log line matching JOB_FAIL|failed|Traceback|exit rc=[1-9]|MISMATCH|CAP;
(c) a RUNNING training VM (gcloud via `. ~/oc/fable/gcp_env.sh`, names eta-ft-gpu5/6/7) with nvidia-smi utilization 0% on 3 consecutive checks while its driver is in a training or decode step;
(d) no new log line from a driver for 45 minutes.

On each alert:
- append one line to ~/oc/fable/ALERTS.log (time, track, kind, the exact log line);
- send a ubus message to eta-stt-orch@cowork, if a shell route to ubus exists on t4 or the Mini. Find one (look in ~/oc, ~/.local/bin, the bc watchdog scripts, or a ubus HTTP endpoint). If none exists, say so; the ALERTS.log route is then enough.

De-duplicate alerts: one per distinct line. Patch ~/oc/fable/status_all.py so that its first line prints the ALERTS.log lines from the last 60 minutes. Back up the file first.

Test it: inject a fake JOB_FAIL line into a COPY of a log, run one cycle against the copy, and show that the alert fires once.

## Task 2: L4 scoring machine
Create eta-eval-l4-1, a g2-standard-16 with one L4, using the deep learning image family common-cu129-ubuntu-2204-nvidia-580 from project deeplearning-platform-release, a 400GB pd-ssd boot disk and the ssh key ~/.ssh/eta_ft_gpu.pub. Sweep the zones asia-south1-a/b/c, asia-southeast1-a/b/c and asia-northeast1-a/b/c. Then:
- Install python3-dev, build-essential, ffmpeg and libsndfile1, then uv.
- Build two venvs: venv_nemo with nemo_toolkit[asr]==2.2.1 and torch 2.5.1 cu124, and venv_hf with transformers 4.48.3 and torch 2.5.1 cu124.
- Prove CUDA works in both by running torch.cuda.is_available() and printing the device name.
- Copy the frozen eval set: the 572 held-out windows and audio used by ~/oc/fable/sttft-v2-20261205/extra/score_ftfill.py and ~/oc/fable/termmetrics-v2-20261206/tm2.py. Find the paths in those scripts, then verify the checksums against the project doc STT-EVAL-FREEZE (copy at ~/oc/fable/STT-EVAL-FREEZE-06DEC.md if present, otherwise the md5s listed in the scripts' manifests).
- Write ~/oc/fable/stt-ops-20261206/eval_vm.env with the VM name, zone and IP.
- Do NOT stop this VM. It stays up.

## Rules
- Use pid files, never pkill -f or pgrep -f patterns that can match your own shell.
- Do not touch gpu5, gpu6, gpu7, eta-medgemma-1, the training trees (read-only for you) or ~/dev/eta-lab-run.
- No hard deletes. Ids, counts and paths only in messages.

## Output
A ubus report to eta-stt-orch@cowork of 10 lines or fewer, naming the model that served you. Write .bc/stt-ops-build.done when finished. Time cap: 90 minutes.
