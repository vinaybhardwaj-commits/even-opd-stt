"""Winner = the run/eval with the LOWEST dev CER among evals whose FLEURS CER <= 1.10 x base (clinical recall is logged but NOT used: 10 dev terms is too noisy). Copies that run's best_ok.pt to work/winner.pt."""
import json,glob,os,shutil,argparse
ap=argparse.ArgumentParser(); ap.add_argument("--work",default="work"); a=ap.parse_args()
runs=[]
for d in sorted(glob.glob(a.work+"/lr*")):
    if not os.path.exists(d+"/evals.jsonl"): continue
    ev=[json.loads(l) for l in open(d+"/evals.jsonl")]; q=[e for e in ev if e["ok_f"]]
    top=min(q,key=lambda e:e["cer"]) if q else None
    base=json.load(open(d+"/dev_base.json")) if os.path.exists(d+"/dev_base.json") else {}
    runs.append({"run":os.path.basename(d),"lr":os.path.basename(d)[2:],"n_evals":len(ev),"qualifying":len(q),"best_qualifying":top,"base_dev_cer":base.get("cer"),"base_fleurs":base.get("fleurs_cer"),"final":ev[-1],"min_cer_any":min(e["cer"] for e in ev),"has_best_ok":os.path.exists(d+"/ckpt/best_ok.pt")})
cand=[r for r in runs if r["best_qualifying"] and r["has_best_ok"]]
win=min(cand,key=lambda r:r["best_qualifying"]["cer"],default=None)
out={"rule":"lowest dev CER with FLEURS <= +10% of base; clin recall logged only","runs":runs,"winner":win["run"] if win else None,"flag":None}
if win: shutil.copy(os.path.join(a.work,win["run"],"ckpt","best_ok.pt"),a.work+"/winner.pt")
else:
    out["flag"]="NO RUN QUALIFIED (FLEURS guard never held); fell back to final.pt of the lowest-CER run"; r=min(runs,key=lambda r:r["min_cer_any"]); shutil.copy(os.path.join(a.work,r["run"],"ckpt","final.pt"),a.work+"/winner.pt"); out["winner"]=r["run"]+" (fallback final.pt)"
json.dump(out,open(a.work+"/sweep_result.json","w"),indent=1); print(json.dumps(out,indent=1)[:3000])
