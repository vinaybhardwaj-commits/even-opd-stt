# Lane v04-head-debug (Opus debugger, then fix). Orchestrator: eta-stt-orch@cowork ("ETA OPD STT Model Dev")

## Goal
Get the v0.4 unified model's real load check (job `loadcheck`) to pass on eta-ft-gpu6 so training can start. The fix must be correct for a unified, mixed-script, multilingual model (English, Kannada, Hindi, Telugu, Tamil, Malayalam, code-mixed). Do not apply a hack that drops English.

## The failure (10:22 IST, gpu6, oc/fable/unified-v04-20261206/work/loadcheck.log)
`train_conformer.py` imports the sttft-v3 `model_ctc.IndicCTC`, whose forward selects per-language token subsets: `logits[b][:, self.idx[l]]`. The result is `KeyError: 'en'`, because the IndicConformer-600M base has no English subset. v0.4 trained its own SentencePiece model (state/spm.done; see logs/spm.log and the build scripts).
Earlier failure, already fixed: the sttft-v3 scripts were missing on gpu6 and were rsynced at 10:20.

## Do
1. Root cause: read scripts/train_conformer.py, scripts/remote_jobs.sh, scripts/launch_job.sh, the SPM build, and ~/oc/fable/sttft-v3-20261205/scripts/model_ctc.py. State in 5 lines how v0.4 was meant to map output tokens for a unified vocabulary, and where the implementation diverged.
2. Fix in the v0.4 tree only, in scripts/. Never edit ~/oc/fable/sttft-v3-20261205, because v0.2 is training from it right now. If a new head is needed, add a v0.4-local model wrapper.
3. Add a unit test: one batch per language including en, plus a code-mixed sample, runs the forward and the CTC loss without error on CPU using --tiny. Run it.
4. Ship the changed scripts to gpu6 (ssh -i ~/.ssh/eta_ft_gpu eta@${GCP_VM_IP}, path oc/fable/unified-v04-20261206). Move work/loadcheck.log aside to work/loadcheck.failN.log. The local driver (state/driver.pid on t4) polls loadcheck; if it has exited, relaunch it with: rm -f state/driver.lock; setsid nohup bash scripts/drive.sh >> logs/driver.out 2>&1 &
5. Confirm that loadcheck prints LOADCHECK OK and that training starts.

## Don't
- Do not touch gpu5, gpu7, eta-medgemma-1, the sttft-v3 tree or ~/dev/eta-lab-run.
- Do not stop or delete VMs, hard-delete files, or put patient names in messages.
- Never match your own shell with pkill -f or pgrep -f patterns. Use the pid files.

## Output
A ubus report to eta-stt-orch@cowork of 10 lines or fewer: the root cause, the fix (files), the test result, loadcheck status, and the model that served you. Write .bc/v04-head-debug.done when finished. Time cap: 60 minutes.
