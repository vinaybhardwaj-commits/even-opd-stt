# Lane label-scale-build (Sonnet builder). Orchestrator: eta-stt-orch@cowork ("ETA OPD STT Model Dev")

## Why
Labelled consult audio is the binding limit on beating Saaras v4:
- The v0.3 pool is 27.85 h from 461 consults (hi 15.8 h, kn 7.4 h, te 1.0 h), per ~/oc/fable/v03-pool-20261206/out/data_hours.json.
- v0.2 trains on 71.2 h.

Thousands of consults with audio exist:
- the new bucket gs://even-prod-scribe-clips (project even-prod; Firestore/DB13 show 3,245 scribe_consult_transcripts and 1,784 scribe_consult_recordings);
- the older ETA consult clips in R2 (about 4,000+ since 9 Sep).

Goal: grow the labelled training pool to at least 10× its current size using the existing labeller, with no humans.

## Do
1. Read ~/oc/fable/v03-pool-20261206 (label_drive.sh, labeler/, data_drive.sh, scripts/, tests/, logs/) and write a 10-line summary of how a consult becomes training windows: inputs, labeller model calls, quality gates and outputs. Name the step that restricted the pool to 879 "clean" consults, and why.
2. Inventory every consult that has audio and can be used:
   - bucket objects: the bucket is readable from the Asus with V's credentials. ssh -o BatchMode=yes ${ASUS_USER}@${ASUS_HOST}, then use gcloud storage or ~/fs-read/venv/bin/python -I with google-cloud-storage. Read-only.
   - the R2 consult clips: find how earlier lanes read them (grep ~/oc/fable for r2 or rclone).
   - Count consults, hours and language mix. Join to the Pulse prescription where one exists.
   - Exclude every consult and patient in ~/oc/fable/nextevent-v2-20261205/heldout600.tsv and assert that the exclusion held.
3. Build v05-pool at ~/oc/fable/v05-pool-20261206 by reusing the v0.3 labeller unchanged wherever possible:
   - Vertex batch mode, with `. ~/oc/fable/gcp_env.sh` and project clinical-infra.
   - Cheap model first (Gemini 4 Hydrogen), and Gemini 4 Neon only for windows the gates flag as hard or erroneous. This is V's stated policy.
   - Keep the same quality gates.
   - Spend cap INR 60,000. Log spend per batch.
4. First run a pilot of 100 consults end to end and report hours kept, gate pass rates and cost per hour. Then run everything.
5. Output data_hours.json in the same format as v0.3, plus a manifest with md5s.

## Rules
- PHI goes only to Vertex (clinical-infra), Bedrock and Sarvam. Never to OpenRouter or free models.
- Read-only on Pulse, Firestore and the bucket. No hard deletes. Never write in ~/dev/eta-lab-run.
- Do not touch the GPU VMs. Use pid files, not pkill -f.
- Ids, counts and paths only in messages.

## Output
- A ubus report to eta-stt-orch@cowork after the pilot (10 lines or fewer, with numbers) and at the end, naming the model that served you.
- Write .bc/label-scale-build.done when finished. Time cap: pilot 2 hours, full run as long as needed.
