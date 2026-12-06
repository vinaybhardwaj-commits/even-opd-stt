. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# D7: upload to gs://clinical-infra-eta-models/indicconformer600m-consult-ft-v02/ with SHA256SUMS (not deployed anywhere)
cd out/pkg && rm -f SHA256SUMS && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS && wc -l SHA256SUMS && cd $W
gcloud storage cp -r out/pkg/* $MODEL_BUCKET/ >> logs/upload_model.log 2>&1 || exit 1
gcloud storage ls -r $MODEL_BUCKET/ | head -5 >> logs/upload_model.log; gcloud storage ls $MODEL_BUCKET/SHA256SUMS || exit 1
gcloud storage cp $MODEL_BUCKET/SHA256SUMS /tmp/SHA256SUMS.remote && cmp /tmp/SHA256SUMS.remote out/pkg/SHA256SUMS && log "uploaded; SHA256SUMS verified remote==local"
