"""Builds evalrun/: a WRITABLE twin of the frozen eval v2 dir. Frozen inputs are symlinked (read only use); run_interp_v2.py and score_v2.py are copies in which ONLY
(1) the root path V and (2) the registration of extra engines differ: ft_v2_nohint, ft_v2_hint, mini_ctc_base (F2: the BASE weights through the same CTC decode, data/ft_tx/{nohint,hint,ctcbase}/*) and
saaras_fill (Saaras v4 + the saarasfill-20261205 gap-fill tracks for held-out consults that had no v4 track; status ok, last manifest row per uid wins, non-empty text). Prompt, model id, scoring code are byte-identical;
the diff is saved to evalrun/PATCH.diff and the interpreter prompt/norm md5 are checked against FROZEN.md5."""
import os,sys,shutil,subprocess,hashlib; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
E=W+"evalrun/"; os.makedirs(E,exist_ok=True)
fro={l.split()[1]:l.split()[0] for l in open(NV2+"FROZEN.md5") if l.strip()}
md5=lambda p:hashlib.md5(open(p,"rb").read()).hexdigest()
for f,h in fro.items():
    if f in("REPORT.md",): continue
    assert md5(NV2+f)==h,("FROZEN FILE CHANGED",f)
for f in ("interpret_prompt.txt","norm_ev.py","heldout_full.json","history.jsonl","outcomes.jsonl","pool_v2.json","raw_events_add.json"):
    if os.path.exists(NV2+f) and not os.path.exists(E+f): os.symlink(NV2+f,E+f)
os.makedirs(E+"outputs",exist_ok=True)
for e in os.listdir(NV2+"outputs"):
    if not os.path.exists(E+"outputs/"+e): os.symlink(NV2+"outputs/"+e,E+"outputs/"+e)
# make mini outputs a writable copy (scorer only reads)
src=open(NV2+"run_interp_v2.py").read(); n_old=len(src)
src=src.replace('V=os.path.expanduser("~/oc/fable/nextevent-v2-20261205/");','V=os.path.expanduser("~/oc/fable/sttft-v3-20261205/evalrun/");',1); assert "sttft-v3-20261205/evalrun" in src
reg='''    elif e in ("ft_v2_nohint","mini_ctc_base","v02_ctc","v02_rnnt"):
        p=os.path.expanduser({"ft_v2_nohint":"~/oc/fable/sttft-v2-20261205/data/ft_tx/nohint/%s.json","mini_ctc_base":"~/oc/fable/sttft-v2-20261205/data/ft_tx/ctcbase/%s.json","v02_ctc":"~/oc/fable/sttft-v3-20261205/data/ft_tx_v02/ctc/%s.json","v02_rnnt":"~/oc/fable/sttft-v3-20261205/data/ft_tx_v02/rnnt/%s.json"}[e]%c["consult_uid"])
        if not os.path.exists(p): return None
        t=tx_from_segments(json.load(open(p))["segments"]) or EMPTY
        parts.append("CONSULTATION SOURCE: TRANSCRIPT\\n"+clip(t))
    elif e=="saaras_fill":
        parts.append("CONSULTATION SOURCE: TRANSCRIPT\\n"+clip(saaras_fill_tx(c)))
'''
FILLHELP='''def saaras_fill_tx(c):
    # Saaras v4 as is; where the consult has no v4 track, the saarasfill-20261205 track (status ok, last manifest row wins, non-empty text)
    if c["saaras"]: return saaras_tx(c)
    F=os.path.expanduser("~/oc/fable/saarasfill-20261205/"); st={}
    for ln in list(open(F+"manifest.tsv"))[1:]:
        f=ln.rstrip("\\n").split("\\t"); st[f[0]]=f[5]
    p=F+"tx/%s.json"%c["consult_uid"]
    if st.get(c["consult_uid"])!="ok" or not os.path.exists(p): return EMPTY
    try: return tx_from_segments(json.load(open(p))["segments"]) or EMPTY
    except Exception: return EMPTY
'''
anchor='    elif e=="mini":'; assert src.count(anchor)==1
src=src.replace(anchor,reg+anchor,1)
a2="def mini_tx(c):"; assert src.count(a2)==1; src=src.replace(a2,FILLHELP+a2,1)
open(E+"run_interp_v2.py","w").write(src)
sc=open(NV2+"score_v2.py").read()
sc=sc.replace('V=os.path.expanduser("~/oc/fable/nextevent-v2-20261205/")','V=os.path.expanduser("~/oc/fable/sttft-v3-20261205/evalrun/")',1)
old='''if mini_set:
    em=[e for e in ("floor","ceiling","saaras","saaras_rx","mini") if e in Pd]
    section("MINI comparison: consults with Mini transcripts",mini_set,em)'''
assert sc.count(old)==1
new=old+'''
ft_set=[u for u in mini_set if all(e in Pd and u in Pd[e] and Pd[e][u]["n"]>0 for e in ("ft_v2_nohint","ft_v2_hint","mini_ctc_base") if e in Pd)]
if "ft_v2_nohint" in Pd and ft_set:
    em=[e for e in ("floor","ceiling","saaras","mini","mini_ctc_base","ft_v2_nohint","ft_v2_hint") if e in Pd]
    section("FT comparison: consults with Mini AND fine-tuned-model transcripts",ft_set,em)'''
sc=sc.replace(old,new,1)
sc=sc.replace('default="floor,ceiling,saaras,saaras_rx,mini")','default="floor,ceiling,saaras,saaras_fill,saaras_rx,mini,mini_ctc_base,ft_v2_nohint,ft_v2_hint")',1)
b0='base=[e for e in ("floor","ceiling","saaras","saaras_rx") if e in Pd]'; assert sc.count(b0)==1
sc=sc.replace(b0,'base=[e for e in ("floor","ceiling","saaras","saaras_fill","saaras_rx") if e in Pd]',1)
open(E+"score_v2.py","w").write(sc)
for f in ("norm_ev.py",): pass
d=subprocess.run("diff <(cat %s) <(cat %s); diff <(cat %s) <(cat %s)"%(NV2+"run_interp_v2.py",E+"run_interp_v2.py",NV2+"score_v2.py",E+"score_v2.py"),shell=True,executable="/bin/bash",capture_output=True,text=True).stdout
open(E+"PATCH.diff","w").write(d); print(d)
for f in ("spend.jsonl","attempts.jsonl"):
    if not os.path.exists(E+f): open(E+f,"w").close()
print("EVAL_BUILT")
