#!/bin/bash
set -e
. ~/oc/fable/gcp_env.sh
cd ~/oc/fable/sttft-v2-20261205/out/pkg
D=gs://clinical-infra-eta-models/indicconformer600m-consult-ft-v1
[ -s indicconformer600m_consult_ft_v1_onnx_ctc.tar ] || nice -n 10 tar -cf indicconformer600m_consult_ft_v1_onnx_ctc.tar onnx_dropin
nice -n 10 sha256sum indicconformer600m_consult_ft_v1.nemo indicconformer600m_consult_ft_v1_onnx_ctc.tar README.md > SHA256SUMS
gcloud storage cp README.md SHA256SUMS $D/
gcloud storage cp indicconformer600m_consult_ft_v1.nemo indicconformer600m_consult_ft_v1_onnx_ctc.tar $D/
gcloud storage ls -l $D/
echo UPLOAD_DONE
