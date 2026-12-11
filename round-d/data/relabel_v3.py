"""Saaras v3 relabel of D-b disagreement rows through the clinical-infra gateway (box only). Reads the opus tars from export_segments_modal.py,
writes {id, text, lang, err} jsonl (resumable: ids already done are skipped). Spend is capped by SARVAM_CAP_INR via the sarvam_client ledger.
usage: SARVAM_MODEL=saaras:v3 SARVAM_CAP_INR=4700 python relabel_v3.py --tars DIR --out FILE [--threads 8] [--limit N]"""
import argparse, glob, io, json, os, sys, tarfile, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "serve"))
import soundfile as sf, sarvam_client as sc
ap = argparse.ArgumentParser(); ap.add_argument("--tars"); ap.add_argument("--out"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--order", default="")
a = ap.parse_args(); assert sc.MODEL == "saaras:v3", sc.MODEL
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l)
        if r.get("text") is not None: done.add(r["id"])
lk = threading.Lock(); fo = open(a.out, "a"); n = 0
def items():
    """yield (id, bytes); with --order (a jsonl of rows) the rows are processed in that file's order (priority order under the INR cap)"""
    global n
    tfs = [tarfile.open(t) for t in sorted(glob.glob(a.tars + "/*.tar"))]
    idx = {m.name[:-4]: (tf, m) for tf in tfs for m in tf.getmembers()}
    ids = [json.loads(l)["id"] for l in open(a.order)] if a.order else sorted(idx)
    for i in ids:
        if i in done or i not in idx: continue
        n += 1
        if a.limit and n > a.limit: return
        tf, m = idx[i]; yield i, tf.extractfile(m).read()
def one(it):
    i, data = it
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    r = sc.transcribe(x, sr, caller="d-b-v3", tag=i)
    if r.get("err") == "sarvam_cap": print("CAP REACHED", flush=True)
    with lk: fo.write(json.dumps({"id": i, "text": r.get("text"), "lang": r.get("lang"), "err": r.get("err")}, ensure_ascii=False) + "\n"); fo.flush()
with ThreadPoolExecutor(a.threads) as ex:
    for _ in ex.map(one, items()): pass
print("spent INR", sc.spent())
