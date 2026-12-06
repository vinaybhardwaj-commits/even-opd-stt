#!/bin/bash
. ~/oc/fable/gcp_env.sh; D=~/oc/fable/stt-ops-20261206; L=$D/state/eval_vm_up.log; KEY=~/.ssh/eta_ft_gpu
for z in asia-south1-a asia-south1-b asia-south1-c asia-southeast1-a asia-southeast1-b asia-southeast1-c asia-northeast1-a asia-northeast1-b asia-northeast1-c; do
 echo "$(date +%T) try $z" >>$L
 if gcloud compute instances create eta-eval-l4-1 --project=clinical-infra --zone=$z --machine-type=g2-standard-16 --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release --boot-disk-size=400GB --boot-disk-type=pd-ssd --maintenance-policy=TERMINATE --metadata="ssh-keys=eta:$(cat $KEY.pub),install-nvidia-driver=True" --scopes=cloud-platform >>$L 2>&1; then
  IP=$(gcloud compute instances describe eta-eval-l4-1 --zone $z --format="value(networkInterfaces[0].accessConfigs[0].natIP)"); printf "VM=eta-eval-l4-1\nZONE=%s\nIP=%s\nKEY=%s\n" $z $IP $KEY > $D/eval_vm.env; echo "$(date +%T) UP $z $IP" >>$L; exit 0; fi
done; echo ALL_FAILED >>$L
