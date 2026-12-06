#!/bin/bash
# evacuate one GCP training VM: wait for trainer exit, pull work (no audio), verify, stop VM, delete reservation
# usage: evac.sh NAME ZONE IP TREE RES [WAITFILE]
. ~/oc/fable/gcp_env.sh; N=$1 Z=$2 IP=$3 T=$4 RES=$5 WF=$6; E=~/oc/fable/gcp-evac-20261206; L=$E/$N.log; D=$E/$N
K=~/.ssh/eta_ft_gpu; O="-i $K -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30"
log(){ echo "$(date +%T) $*" >> $L; }; mkdir -p $D; log start
for i in $(seq 1 90); do
  [ -n "$WF" ] && [ ! -f "$WF" ] && { sleep 20; continue; }
  m=$(timeout 30 ssh $O eta@$IP "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits" 2>/dev/null | head -1)
  [ "$m" = "0" ] && break; log "gpu mem $m, waiting"; sleep 20; done
log "trainer idle; pulling"
ok=0; for t in 1 2 3 4 5; do rsync -a --partial -e "ssh $O" --exclude "*.wav" --exclude "*.flac" --exclude "*.webm" --exclude "*.mp3" --exclude "/data/" --exclude "/v3/data/" eta@$IP:oc/fable/$T/ $D/$T/ >> $L 2>&1 && { ok=1; break; }; log "rsync try $t failed"; sleep 20; done
[ $ok = 1 ] || { log "PULL FAILED: VM left running"; exit 1; }
rc=$(ssh $O eta@$IP "cd oc/fable/$T && find . -type f ! -name \"*.wav\" ! -name \"*.flac\" ! -name \"*.webm\" ! -name \"*.mp3\" ! -path \"./data/*\" ! -path \"./v3/data/*\" | wc -l" 2>/dev/null); lc=$(cd $D/$T && find . -type f | wc -l)
log "remote files $rc local files $lc"; [ "$lc" -ge "$rc" ] || { log "COUNT MISMATCH: VM left running"; exit 1; }
du -sh $D >> $L; gcloud compute instances stop $N --zone $Z >> $L 2>&1 && log "VM STOPPED"
gcloud compute reservations delete $RES --zone $Z --quiet >> $L 2>&1 && log "RESERVATION $RES released"
log EVAC_DONE
