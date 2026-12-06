#!/bin/bash
# ON the GPU VM: bash scripts/ctx_jobs.sh JOB -> JOB_OK/JOB_FAIL. Runs inside ~/oc/fable/whisperft-20261206 (data and models live there) with the ctx scripts.
cd ~/oc/fable/whisperft-20261206; . ${VENV:-venv}/bin/activate; export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1 LC_ALL=C.UTF-8
C=${CTX:-ctx}; mkdir -p $C/out $C/work; J=$1; echo $$ > $C/work/$J.pid
B=openai/whisper-large-v3-turbo; FT=${FT:-work/best_fp16}; D=${D:-scripts/decode_prompt.py}; WJ=data/heldout_eval.jsonl; AU=data/audio_ho; PJ=${PJ:-$C/prompts.json}
case $J in
 smoke) rm -f $C/out/smoke_*.jsonl
   for m in a0 a1; do python -B $D $FT $WJ $AU $PJ $m $C/out/smoke_$m.jsonl 20 20 || exit 1; done
   python -B - <<PY
import json
a0={json.loads(l)["id"]:json.loads(l) for l in open("$C/out/smoke_a0.jsonl")}; a1={json.loads(l)["id"]:json.loads(l) for l in open("$C/out/smoke_a1.jsonl")}
P=json.load(open("$PJ")); assert len(a0)==20 and len(a1)==20
npr=sum(v["prompt_used"] for v in a1.values()); diff=sum(a0[i]["hyp"]!=a1[i]["hyp"] for i in a1)
echo=sum(1 for v in a1.values() if v["prompt_used"] and P[v["uid"]]["a1"][:25] and P[v["uid"]]["a1"][:25] in v["hyp"])
print("SMOKE prompted",npr,"changed vs a0",diff,"prompt-echo in hyp",echo); 
for i in list(a1)[:3]: print(repr(a0[i]["hyp"][:90]),"|",repr(a1[i]["hyp"][:90]))
assert npr>0 and echo==0 and all(len(v["hyp"])<2000 for v in a1.values())
print("SMOKE_OK")
PY
   ;;
 a0)   python -B $D $FT $WJ $AU $PJ a0 $C/out/ft_a0.jsonl ${DBS:-48} ;;
 a1)   python -B $D $FT $WJ $AU $PJ a1 $C/out/ft_a1.jsonl ${DBS:-48} ;;
 a2)   python -B $D $FT $WJ $AU $PJ a2 $C/out/ft_a2.jsonl ${DBS:-48} ;;
 base_a1) python -B $D $B $WJ $AU $PJ a1 $C/out/base_a1.jsonl ${DBS:-48} ;;
 *) false ;;
esac
rc=$?; [ $rc -eq 0 ] && echo "JOB_OK $J" || echo "JOB_FAIL $J rc=$rc"
