import os, sys, glob, json, random, tarfile, urllib.request, soundfile as sf
D = os.path.expanduser("~/oc/fable/whisperft-20261206/data/")
tgz = D + "ls_dl/test-clean.tar.gz"
if not os.path.exists(tgz) or os.path.getsize(tgz) < 3e8:
    urllib.request.urlretrieve("https://www.openslr.org/resources/12/test-clean.tar.gz", tgz)
with tarfile.open(tgz) as t:
    t.extractall(D + "ls_dl/")
refs = []
for tf in sorted(glob.glob(D + "ls_dl/LibriSpeech/test-clean/*/*/*.trans.txt")):
    for l in open(tf):
        uid, txt = l.strip().split(" ", 1)
        refs.append((os.path.join(os.path.dirname(tf), uid + ".flac"), uid, txt.lower()))
random.Random(7).shuffle(refs)
sel = sorted(refs[:400], key=lambda x: x[1])
out = []
for p, uid, txt in sel:
    x, sr = sf.read(p, dtype="float32"); assert sr == 16000
    sf.write(D + "ls_clean/%s.wav" % uid, x, 16000, subtype="PCM_16"); out.append({"id": uid, "wav": uid + ".wav", "text": txt})
with open(D + "ls_clean/refs.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o) + "\n")
print("LS_DONE", len(out), "utterances, hours %.2f" % (sum(len(sf.read(D + "ls_clean/" + o["wav"])[0]) for o in out) / 16000 / 3600))
