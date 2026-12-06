import os,sys,json,glob,collections,re
sys.dont_write_bytecode=True
S=os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"); sys.path.insert(0,S)
from common import *
from seglib import load_segments,group,apply_override
from numwords import spell_text
import unicodedata
OUT=os.path.expanduser("~/oc/fable/v02-scope-20261205/")
RANGES={"kn":(0x0C80,0x0CFF),"hi":(0x0900,0x097F),"te":(0x0C00,0x0C7F)}
def foreign(text,lang):
    lo,hi=RANGES[lang]
    for ch in text:
        c=unicodedata.category(ch)
        if c[0] in "LM":
            o=ord(ch)
            if not (lo<=o<=hi) and not (ch.isascii() and ch.isalpha()): return True
    return False
held_p=heldout_patients(); held_u=heldout_uids()
pm=json.load(open(LAB+"patient_map.json"))
for r in json.load(open(NV2+"pool_v2.json")): pm.setdefault(r["consult_uid"],r["patient_key"])
plan={x["consult_uid"]:x for x in json.load(open(LAB+"plan.json"))}
split={r["consult_uid"]:r for r in tsv(LAB+"split.tsv")}
cons={r["consult_uid"]:r for r in tsv(LAB+"consults.tsv")}
labels=collections.defaultdict(list)
for l in open(LAB+"labels.jsonl"):
    r=json.loads(l); labels[r["consult_uid"]].append(r)
sidx=json.load(open(OUT+"sidx.json"))
FILL=os.path.expanduser("~/oc/fable/saarasfill-20261205/")
fm={}
for r in tsv(FILL+"manifest.tsv"): fm[r["consult_uid"]]=r
def fill_path(uid):
    r=fm.get(uid)
    if not r or r["status"]!="ok": return None
    fp=FILL+"tx/%s.json"%uid
    try: t=json.load(open(fp)); nw=sum(len((x.get("text") or "").split()) for x in t.get("segments",[]))
    except Exception: return None
    return fp if nw>=1 else None
index={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
test_p={r["patient_key"] for r in split.values() if r["split"]=="test"}
def hrs(u): return float(cons[u]["audio_min"])/60 if u in cons else 0.0
R=collections.OrderedDict()
def add(k,u): R.setdefault(k,[]).append(u)
# ---- stage 1: labelled consults, same order as prep_index
kept=set()
for uid,rs in labels.items():
    pk=rs[0]["patient_key"] or pm.get(uid)
    hasS=uid in sidx or fill_path(uid) is not None
    if uid in held_u or pk in held_p: add("heldout",uid); continue
    if pk in test_p: add("split_test",uid); continue
    if not all(r.get("complete") for r in rs):
        add("incomplete_with_saaras" if hasS else "incomplete_no_saaras",uid)
        continue
    if any(r["canary_hit"] for r in rs): add("canary",uid); continue
    if uid not in sidx: add("no_saaras",uid); continue
    add("kept_complete",uid)
print("labelled total",len(labels))
for k,v in R.items(): print(k,len(v),"audio_h %.1f"%sum(hrs(u) for u in v))
json.dump({k:v for k,v in R.items()},open(OUT+"stage1.json","w"))
print("index size",len(index),"kept_complete in index",sum(1 for u in R["kept_complete"] if u in index),"index not in labelled",sum(1 for u in index if u not in labels))
print("index by fill",sum(1 for i in index.values() if i.get("fill")),"index audio_h %.1f"%sum(hrs(u) for u in index))
# fill route details: incomplete with saaras that are in fill manifest train, and their fate
inc=R["incomplete_with_saaras"]
print("incomplete_with_saaras: in index",sum(1 for u in inc if u in index),"not in index",sum(1 for u in inc if u not in index))
nin=[u for u in inc if u not in index]
print(" not-in-index reasons: in sidx",sum(1 for u in nin if u in sidx),"in fillmanifest",sum(1 for u in nin if u in fm),"fill status",collections.Counter(fm[u]["status"] for u in nin if u in fm), "split",collections.Counter(split[u]["split"] for u in nin))
# canary consults inside fill
cn=R["canary"]; print("canary: split",collections.Counter(split[u]["split"] for u in cn))
# ---- segment-level, per consult, per language (existing index consults)
def groups_for(path,uid,ops):
    return group(apply_override(load_segments(path,retag=True),ops.get(uid,[])))
OPS=json.load(open(W+"data/segs_override.json"))
utts=[json.loads(l) for l in open(W+"data/utts.jsonl")]
ut_by=collections.defaultdict(list)
for u in utts: ut_by[u["uid"]].append(u)
tot=collections.Counter(); byl=collections.defaultdict(collections.Counter); nocons=collections.Counter()
for uid,i in index.items():
    gs=groups_for(i["saaras"],uid,OPS)
    for g in gs:
        d=g["t1"]-g["t0"]; l=g["lang"]; why="kept_to_utts"
        spt,sl,ok=spell_text(g["text"],l)
        if not ok: why="number_unspellable"
        elif foreign(spt,l): why="foreign_script"
        elif re.search(r"\d",spt): why="digit"
        elif d>20.0: why="over20s"
        byl[l][why+"_n"]+=1; byl[l][why+"_h"]+=d/3600; byl[l]["groups_n"]+=1; byl[l]["groups_h"]+=d/3600
    if not ut_by.get(uid): nocons["no_utts_consults"]+=1; nocons["no_utts_ngroups_%s"%("0" if not gs else ">0")]+=1
print("GROUP-LEVEL by lang (approx order; kept_to_utts still subject to short/rate/untranslit)")
for l,c in byl.items(): print(l,{k:(round(v,2) if isinstance(v,float) else v) for k,v in sorted(c.items())})
print(dict(nocons))
print("utts total",len(utts),"hours %.2f"%(sum(u["dur"] for u in utts)/3600))
uh=collections.Counter()
for u in utts: uh[u["lang"]]+=u["dur"]/3600
print("utts hours by lang",{k:round(v,2) for k,v in uh.items()})
# alignment stage
sc=[json.loads(l) for l in open(W+"data/align_scores.jsonl")]
keptids={json.loads(l)["id"] for f in ("train","dev") for l in open(W+"data/%s.jsonl"%f)}
al=collections.defaultdict(collections.Counter)
for s in sc:
    l=s["lang"]; k=s["id"] in keptids
    if k: why="kept"
    elif s["nll_per_tok"]>5.0: why="nll"
    elif s["base_cer"]>0.85: why="cer"
    elif not (1.0<=s["tok_rate"]<=11.5): why="token_rate"
    else: why="unk_or_other"
    al[(l,s["split"])][why+"_n"]+=1; al[(l,s["split"])][why+"_h"]+=s["dur"]/3600
    al[(l,s["split"])]["n"]+=1; al[(l,s["split"])]["h"]+=s["dur"]/3600
for k,c in sorted(al.items()): print("ALIGN",k,{a:(round(b,2) if isinstance(b,float) else b) for a,b in sorted(c.items())})
# consult counts of train/dev
tr=[json.loads(l) for l in open(W+"data/train.jsonl")]; dv=[json.loads(l) for l in open(W+"data/dev.jsonl")]
print("train consults",len({u["uid"] for u in tr}),"dev consults",len({u["uid"] for u in dv}),"train utts",len(tr))
th=collections.Counter(); tc=collections.defaultdict(set)
for u in tr: th[u["lang"]]+=u["dur"]/3600; tc[u["lang"]].add(u["uid"])
print("train hours by lang",{k:round(v,2) for k,v in th.items()},"consults by lang",{k:len(v) for k,v in tc.items()})
# which index consults lost entirely at which stage
idx_l=set(index); utt_l=set(ut_by); trn_l={u["uid"] for u in tr}|{u["uid"] for u in dv}
print("index",len(idx_l),"with utts",len(idx_l&utt_l),"with kept (train+dev)",len(idx_l&trn_l),"index split counts",collections.Counter(i["split"] for i in index.values()))
print("index consults w/ utts but none survive align",len(idx_l&utt_l-trn_l))
# of index consults w/o utts: fill vs not, language of segments
ex=[u for u in idx_l-utt_l]
print("no-utts consults: fill",sum(1 for u in ex if index[u].get("fill")))
