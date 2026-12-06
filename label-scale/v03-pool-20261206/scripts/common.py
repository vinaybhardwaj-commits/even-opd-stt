import os,sys,json,csv,glob,re,time,hashlib
W=os.environ.get("V3_W") or os.path.expanduser("~/oc/fable/v03-pool-20261206/")      # V3_W points the whole pipeline at a smoke directory
LAB0=os.path.expanduser("~/oc/fable/labelrun-v2-20261205/")   # original labels (read-only input)
LAB=W+"labels_v3/"                                                  # v0.2 merged labels (old complete rows + labeller rows for the newly added consults); built by v3_labels_merge.py
SCOPE=os.path.expanduser("~/oc/fable/v02-scope-20261205/")
HO_LAB=os.path.expanduser("~/oc/fable/heldout-labels-20261205/")
NV2=os.path.expanduser("~/oc/fable/nextevent-v2-20261205/")
NV1=os.path.expanduser("~/oc/fable/nextevent-20261205/")
HF_SNAP=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*"))[0] if glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*")) else (W+"data/hfsnap")   # GPU node: data/hfsnap/assets -> data/base (symlink made by the driver)
LANGS={"kn":"kn","hi":"hi","te":"te"}          # IndicConformer languages in scope (59/28/12 %)
def lang2(x):
    x=(x or "").split("-")[0].lower(); return x
def tsv(path):
    with open(path,newline="") as f: return list(csv.DictReader(f,delimiter="\t"))
def log(msg,f=None):
    s=time.strftime("%Y-%m-%dT%H:%M:%S")+" "+msg; print(s,flush=True)
    if f:
        with open(f,"a") as h: h.write(s+"\n")
def heldout_patients():
    s=set()
    for p in (NV2+"heldout_patients600.txt",NV1+"heldout_patients.txt"):
        s|={l.strip() for l in open(p) if l.strip()}
    s|={r["patient_key"] for r in tsv(NV2+"heldout600.tsv")}
    return s
def heldout_uids():
    return {r["consult_uid"] for r in tsv(NV2+"heldout600.tsv")}
def spend(inr,what,note=""):
    with open(W+"spend.jsonl","a") as f: f.write(json.dumps({"t":time.strftime("%Y-%m-%dT%H:%M:%S"),"inr":inr,"what":what,"note":note})+"\n")
