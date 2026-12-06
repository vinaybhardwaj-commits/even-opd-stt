import json,csv,os,collections
F=os.path.expanduser("~/oc/fable/"); W=F+"sttft-v2-20261205/"
def tsv(p): return list(csv.DictReader(open(p),delimiter="\t"))
idx={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
U=[json.loads(l) for l in open(W+"data/utts.jsonl")]
WS=[json.loads(l) for l in open(W+"data/windows.jsonl")]
h6=tsv(F+"nextevent-v2-20261205/heldout600.tsv")
hp=set(r["patient_key"] for r in h6)|{l.strip() for l in open(F+"nextevent-v2-20261205/heldout_patients600.txt") if l.strip()}|{l.strip() for l in open(F+"nextevent-20261205/heldout_patients.txt") if l.strip()}
hu=set(r["consult_uid"] for r in h6)
hadd=tsv(F+"nextevent-v2-20261205/heldout_add.tsv") if os.path.exists(F+"nextevent-v2-20261205/heldout_add.tsv") else []
hu|={r.get("consult_uid") for r in hadd}; hp|={r.get("patient_key") for r in hadd if r.get("patient_key")}
hf=json.load(open(F+"nextevent-v2-20261205/heldout_full.json"))
print("heldout_full type",type(hf).__name__, (list(hf)[:3] if isinstance(hf,dict) else hf[0].keys() if hf and isinstance(hf[0],dict) else None))
dec_u={json.loads(l)["uid"] for l in open(W+"data/decode_segs.jsonl")}
uu={u["uid"] for u in U}; up={idx[u]["patient_key"] for u in uu}
dev_p={idx[u["uid"]]["patient_key"] for u in U if u["split"]=="dev"}; tr_p={idx[u["uid"]]["patient_key"] for u in U if u["split"]=="train"}
print("utts uids",len(uu),"patients",len(up))
print("uid∩heldout600",len(uu&hu),"patient∩heldout",len(up&hp),"uid∩decode_segs",len(uu&dec_u))
dp=set()
for r in h6:
    if r["consult_uid"] in dec_u: dp.add(r["patient_key"])
print("decode_segs uids in heldout600",len(dec_u&hu),"of",len(dec_u))
print("train∩dev patients",len(tr_p&dev_p))
# audio path / saaras path collisions with heldout
ha={os.path.basename(os.path.dirname(r["saaras_path"].split("/tracks/")[0]+"/x")) for r in h6}
ap=collections.Counter(idx[u]["audio"]["path"] for u in uu)
hap={r["audio_path"].split("clips/")[1].split("/consult.flac")[0] for r in h6 if "clips/" in r["audio_path"]}
print("audio path ∩ heldout audio",len(set(ap)&hap))
# same doctor-room-minute near duplicates: heldout consult times vs index? skip
print("utts split counts",collections.Counter(u["split"] for u in U))
print("windows split",collections.Counter(w["split"] for w in WS))
