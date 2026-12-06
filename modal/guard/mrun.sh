#!/bin/bash
# THE ONLY WAY to start Modal compute for this project.  usage:
#   guard/mrun.sh <job-name> <gpu: A100-80GB|A100-40GB|H100|L40S|L4|T4|CPU> <max-hours> <app.py>[::fn] [args...]
# Enforces: workspace ${MODAL_WORKSPACE} via profile ale; app name must start eta-stt-; caps USD 150/day and USD 250/project
# on WORST-CASE cost (max-hours x list price x 1.25 for CPU/mem). The app must read ETA_GPU and ETA_MAX_S.
set -u
G=$HOME/oc/fable/modal-20261206/guard; L=$G/ledger.tsv; M=$HOME/oc/fable/modal-20261206/venv/bin/modal
DAY_CAP=150; PROJ_CAP=250
job=$1 gpu=$2 hrs=$3 app=$4; shift 4; f=${app%%::*}
declare -A P=([A100-80GB]=2.69 [A100-40GB]=2.19 [H100]=4.29 [L40S]=1.99 [L4]=0.74 [T4]=0.54 [CPU]=0.30)
[ -n "${P[$gpu]:-}" ] || { echo "REFUSED: gpu $gpu not in price list"; exit 9; }
[ -f "$f" ] || { echo "REFUSED: no app file $f"; exit 9; }
grep -qE "modal\.App\([\"']eta-stt-" "$f" || { echo "REFUSED: app name must start eta-stt-"; exit 9; }
if grep -nE "min_containers|keep_warm|buffer_containers|@modal\.(web_endpoint|fastapi_endpoint|asgi_app|wsgi_app)|\.deploy\(" "$f"; then echo "REFUSED: warm pools, endpoints and deploys are banned"; exit 9; fi
grep -q "ETA_MAX_S" "$f" && grep -q "ETA_GPU" "$f" || { echo "REFUSED: app must set timeout from ETA_MAX_S and gpu from ETA_GPU"; exit 9; }
grep -qE "max_containers *= *1\b" "$f" || { echo "REFUSED: app must set max_containers=1"; exit 9; }
worst=$(python3 -c "print(round($hrs*${P[$gpu]}*1.25,2))")
exec 9>$G/.lock; flock 9
touch $L; today=$(date +%F)
read day proj < <(python3 - "$L" "$today" <<'PY'
import sys
d=p=0.0
for r in open(sys.argv[1]):
    c=r.rstrip("\n").split("\t")
    if len(c)<7: continue
    v=float(c[6]) if c[5]=="DONE" else float(c[4])   # DONE rows count actual, open rows count worst case
    p+=v; d+=v if c[0].startswith(sys.argv[2]) else 0
print(round(d,2),round(p,2))
PY
)
python3 -c "import sys; sys.exit(0 if $day+$worst<=$DAY_CAP and $proj+$worst<=$PROJ_CAP else 1)" || { echo "REFUSED: cap. today=$day project=$proj this job worst=$worst caps $DAY_CAP/$PROJ_CAP"; exit 8; }
id=$(date +%F_%H%M%S)_$job
printf "%s\t%s\t%s\t%s\t%s\tOPEN\t0\n" "$id" "$job" "$gpu" "$hrs" "$worst" >> $L; flock -u 9
echo "RESERVED $id worst=\$${worst} today_before=\$${day} project_before=\$${proj}"
t0=$(date +%s)
MODAL_PROFILE=ale ETA_GPU=$gpu ETA_MAX_S=$(python3 -c "print(int($hrs*3600))") timeout $(python3 -c "print(int($hrs*3600)+600)") $M run "$app" "$@"; rc=$?
el=$(( $(date +%s)-t0 )); act=$(python3 -c "print(round(min($el/3600,$hrs)*${P[$gpu]}*1.25,2))")
flock $G/.lock python3 - "$L" "$id" "$act" <<'PY'
import sys
L,i,a=sys.argv[1:]; rows=open(L).read().splitlines()
open(L,"w").write("\n".join("\t".join(c[:5]+["DONE",a]) if (c:=r.split("\t"))[0]==i else r for r in rows)+"\n")
PY
echo "FINISHED $id rc=$rc elapsed_s=$el est_cost=\$${act}"; exit $rc
