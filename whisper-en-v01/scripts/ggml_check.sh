#!/bin/bash
# t4 CPU: run the converted ggml (whisper.cpp) on 3 held-out English windows, compare with the HF decode of the same windows; quantise to q5_0 if the binary exists.
W=$HOME/oc/fable/whisperft-20261206; cd $W; . venv/bin/activate
CLI=$W/ext/whisper.cpp/build/bin/whisper-cli; [ -x $CLI ] || CLI=$W/ext/whisper.cpp/build/bin/main
Q=$W/ext/whisper.cpp/build/bin/whisper-quantize; [ -x $Q ] || Q=$W/ext/whisper.cpp/build/bin/quantize
M=$W/out/ggml/ggml-model.bin
[ -x $Q ] && [ ! -s out/ggml/ggml-model-q5_0.bin ] && nice -n 10 $Q $M out/ggml/ggml-model-q5_0.bin q5_0 > logs/quantize.log 2>&1
python - <<PY
import json,subprocess,os,re
W=os.path.expanduser("~/oc/fable/whisperft-20261206/")
hy={json.loads(l)["id"]:json.loads(l) for l in open(W+"out/ho/best.jsonl")}
win=[json.loads(l) for l in open(W+"data/heldout_eval.jsonl")]
sel=[o for o in win if o["id"] in hy and 8<o["dur"]<22 and len(o["text"].split())>=20][:3]
import jiwer
from transformers import WhisperTokenizer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
n=EnglishTextNormalizer(WhisperTokenizer.from_pretrained("openai/whisper-large-v3-turbo").english_spelling_normalizer)
cli=os.environ.get("CLI") or "$CLI"
out={"windows":[o["id"] for o in sel],"cli":cli,"results":{}}
for tag,m in (("f16",W+"out/ggml/ggml-model.bin"),("q5_0",W+"out/ggml/ggml-model-q5_0.bin")):
    if not os.path.exists(m): continue
    wers=[];txts=[]
    for o in sel:
        p=subprocess.run([cli,"-m",m,"-f",W+"data/audio_ho/%s/%s.wav"%(o["uid"],o["id"]),"-l","en","-nt","-np","-t","6","-bs","1","-bo","1"],capture_output=True,text=True,timeout=900)
        t=re.sub(r"\s+"," ",p.stdout).strip(); txts.append(t); ref=n(hy[o["id"]]["hyp"]).strip(); h=n(t).strip()
        wers.append(jiwer.wer(ref,h) if ref and h else 1.0)
    out["results"][tag]={"wer_vs_hf_greedy":[round(x,3) for x in wers],"mean":round(sum(wers)/len(wers),4),"sample":txts[0][:200]}
json.dump(out,open(W+"out/ggml_check.json","w"),indent=1); print(json.dumps(out,indent=1)); print("GGML_CHECK_DONE")
PY
