. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
# starts the long-segment split planner as 3 detached CPU shards (flock per shard; safe to re-run) and returns immediately; stage s08 waits for the merged file
for k in 0 1 2; do
  [ -s data/segs_split_$k.json ] && continue
  setsid nohup bash -c "exec 8>$W/state/split_$k.lock; flock -n 8 || exit 0; cd $W; OMP_NUM_THREADS=1 nice -n 12 $PY -B scripts/v3_long_split.py $k 3 >> logs/long_split_$k.out 2>&1" > /dev/null 2>&1 < /dev/null 9>&- &
done
sleep 3; echo "long split shards launched"
