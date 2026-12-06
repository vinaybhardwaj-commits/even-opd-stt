#!/bin/bash
O="-i $HOME/.ssh/eta_ft_gpu -o StrictHostKeyChecking=no -o BatchMode=yes"
for pair in ${GCP_VM_IP}:sttft-v3-20261205 ${GCP_VM_IP}:unified-v04-20261206; do
  h=${pair%%:*}; t=${pair#*:}; echo "== $t"
  timeout 50 ssh $O eta@$h "cd oc/fable/$t && find . -type f -size +200M -printf '%s %TH:%TM %p\n'" | sort -k3 | awk '{printf "%.1fG %s %s\n",$1/1e9,$2,$3}' | head -45
done
