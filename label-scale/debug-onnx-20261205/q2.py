import os,sys,json,glob,collections
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
rows={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
dec={json.loads(l)["uid"] for l in open(W+"data/decode_segs.jsonl")}
miss=[u for u in rows if u not in dec]
print("heldout",len(rows),"decoded",len(dec),"in_heldout",len(dec&set(rows)),"missing",len(miss))
why=collections.Counter()
for u in miss:
    p=NV1+"mini_tx/"+u+".json"; r=rows[u]
    if not os.path.exists(p): reason="no_mini_tx_file"; st=None
    else:
        t=json.load(open(p)); st=t.get("status"); reason="mini_tx_status=%s"%st if st!="ok" else "status_ok_but_absent"
    why[reason]+=1
    extra=""
    if os.path.exists(p): extra=json.dumps({k:v for k,v in t.items() if k not in("segments",)})[:200]
    print(u,r["lang"],r["minutes"],r["words"],r["saaras_mode"],reason,extra)
print(why)
print("mini_tx files total",len(glob.glob(NV1+"mini_tx/*.json")))
