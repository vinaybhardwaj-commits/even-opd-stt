#!/bin/bash
# selective evac: pull code, logs, small files and named checkpoints only; verify key files by size; stop VM; delete reservation.
# usage: evac2.sh NAME ZONE IP TREE RES "keyfile1 keyfile2 ..." [extra rsync excludes...]
. ~/oc/fable/gcp_env.sh; N=$1 Z=$2 IP=$3 T=$4 RES=$5 KEYS=$6; shift 6
E=~/oc/fable/gcp-evac-20261206; L=$E/$N.log; D=$E/$N
O="-i $HOME/.ssh/eta_ft_gpu -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30"
log(){ echo "$(date +%T) $*" >> $L; }; log "evac2 start (selective)"
rm -rf $D/$T/venv   # pulled venv copy from evac v1; reproducible, VM disk keeps original
X=(--exclude "*.wav" --exclude "*.flac" --exclude "*.webm" --exclude "*.mp3" --exclude "/venv/" --exclude "/data/" --exclude "/v3/data/" --exclude "__pycache__/")
for x in "$@"; do X+=(--exclude "$x"); done
ok=0; for t in 1 2 3 4 5 6; do rsync -a --partial "${X[@]}" -e "ssh $O" eta@$IP:oc/fable/$T/ $D/$T/ >> $L 2>&1 && { ok=1; break; }; log "rsync try $t failed"; sleep 20; done
[ $ok = 1 ] || { log "PULL FAILED: VM left running"; exit 1; }
for k in $KEYS; do r=$(ssh $O eta@$IP "stat -c %s oc/fable/$T/$k" 2>/dev/null); l=$(stat -c %s $D/$T/$k 2>/dev/null); log "key $k remote=$r local=$l"; [ -n "$r" ] && [ "$r" = "$l" ] || { log "KEY MISMATCH $k: VM left running"; exit 1; }; done
du -sh $D >> $L; df -h / | tail -1 >> $L
gcloud compute instances stop $N --zone $Z >> $L 2>&1 && log "VM STOPPED"
gcloud compute reservations delete $RES --zone $Z --quiet >> $L 2>&1 && log "RESERVATION $RES released"
log EVAC_DONE
