"""Consults with no kn/hi/te utterance after prepare_data (Saaras en-IN, Latin script, text-lid en-IN on a 5-consult check) -> data/english_consults.tsv, left out of this run, for a later Whisper fine-tune."""
import os,sys,json,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import W
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]; have={json.loads(l)["uid"] for l in open(W+"data/utts.jsonl")}
n=0;h=0.0
with open(W+"data/english_consults.tsv","w") as f:
    f.write("consult_uid\tsplit\tpatient_key\tsaaras_track\taudio_path\tr2_prefix\tsaaras_hours\twords\tlatin_letter_frac\n")
    for i in idx:
        if i["consult_uid"] in have: continue
        sg=json.load(open(i["saaras"]))["segments"]; txt=" ".join((s.get("text") or "") for s in sg); L=len(re.findall(r"[A-Za-z]",txt)); N=len(re.findall(r"[^\W\d_]",txt))
        d=sum(((s.get("extras") or {}).get("clip_t1_s") or 0)-((s.get("extras") or {}).get("clip_t0_s") or 0) for s in sg); h+=d/3600; n+=1
        f.write("\t".join(map(str,[i["consult_uid"],i["split"],i["patient_key"],i["saaras"],i["audio"]["path"],i["audio"].get("r2_prefix",""),round(d/3600,3),len(txt.split()),round(L/max(1,N),3)]))+"\n")
print("ENGLISH_TSV",n,"consults",round(h,1),"h")
