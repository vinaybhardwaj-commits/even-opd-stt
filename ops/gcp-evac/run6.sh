cd ~/oc/fable/gcp-evac-20261206
setsid nohup ./evac2.sh eta-ft-gpu6 asia-northeast3-b ${GCP_VM_IP} unified-v04-20261206 eta-a100-ne3b "work/whisper/best/model-00001-of-00002.safetensors work/whisper/final/model-00001-of-00002.safetensors" "/work/loadcheck*/" "/work/whisper/last/" > run6.out 2>&1 < /dev/null &
echo $! > evac2-gpu6.pid; sleep 30; cat evac2-gpu6.pid; ps -p $(cat evac2-gpu6.pid) -o pid,etime,args | tail -1; tail -n 2 eta-ft-gpu6.log; cat run6.out
