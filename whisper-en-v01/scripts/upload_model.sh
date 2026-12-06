#!/bin/bash
set -e
. ~/oc/fable/gcp_env.sh
cd ~/oc/fable/whisperft-20261206/out/pkg
D=gs://clinical-infra-eta-models/whisper-large-v3-turbo-consult-en-v01
nice -n 10 gcloud storage cp -r ./* $D/
gcloud storage ls -l -r $D/ | tail -30
echo UPLOAD_DONE
