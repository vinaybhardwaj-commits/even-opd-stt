cd ~/oc/fable/whisperft-20261206/ext
C=whisper.cpp/build/bin/whisper-cli
for f in $(ls ../data/audio_ho/*/*.wav | head -40); do d=$(python3 -c "import soundfile as sf;print(round(sf.info(\"$f\").duration))"); [ $d -ge 12 ] && [ $d -le 20 ] && { echo $f; break; }; done > /tmp/cmp_f.txt
F=$(cat /tmp/cmp_f.txt); echo "clip $F"
for m in ggml-large-v3-turbo-official.bin out_base/ggml-model.bin; do echo "== $m"; /usr/bin/time -f "%es" nice -n 5 $C -m $m -f $F -l en -nt -np -t 6 -bs 1 -bo 1 2>&1 | tail -4; done
echo CMP_DONE
