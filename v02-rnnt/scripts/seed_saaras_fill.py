"""saaras_fill = Saaras v4 as is + gap-fill transcripts for the held-out consults that had no v4 track. For the consults that DO have a v4 track the interpreter input is byte-identical to engine
'saaras', so its 3 frozen runs are copied (not re-drawn: paired, cheaper); only consults with a gap-fill transcript need new interpreter runs (run_interp_v2.py saaras_fill; cached files are skipped)."""
import os,sys,json,glob,shutil; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
sel=json.load(open(NV2+"heldout_full.json")); n=0; nfill=0
F=os.path.expanduser("~/oc/fable/saarasfill-20261205/"); st={}
for r in tsv(F+"manifest.tsv"): st[r["consult_uid"]]=r["status"]
for c in sel:
    if not c["saaras"]:
        nfill+=int(st.get(c["consult_uid"])=="ok"); continue
    for k in (1,2,3):
        src=NV2+"outputs/saaras/run%d/%s.json"%(k,c["consult_uid"])
        if not os.path.exists(src): continue
        dst=W+"evalrun/outputs/saaras_fill/run%d/%s.json"%(k,c["consult_uid"]); os.makedirs(os.path.dirname(dst),exist_ok=True)
        if os.path.exists(dst): continue
        d=json.load(open(src)); d["engine"]="saaras_fill"; d["seeded_from"]="saaras"; json.dump(d,open(dst,"w")); n+=1
print("SEEDED",n,"files; consults needing fresh runs (no v4 track, fill ok):",nfill,"of",sum(1 for c in sel if not c["saaras"]),"without a v4 track; total",len(sel))
