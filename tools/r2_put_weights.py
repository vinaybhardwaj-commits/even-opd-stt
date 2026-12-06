#!/usr/bin/env python3
"""Upload model weights listed in weights_list.tsv to Cloudflare R2 (bucket eta-lab-results, prefix stt-models/<version>/).

For each non-public row: compute sha256 + size, skip if the object already exists with the same size and
sha256 metadata, else multipart-upload with metadata sha256, then HEAD-verify, and append one row to
weights_uploaded.tsv (version, r2_key, size, sha256, status, utc_time, etag).

Credentials: 3-line file (access key id / secret / endpoint url) at ~/.claude/secrets/r2_lab_results_write, read
in-process, never printed or logged. Needs: pip install boto3.

  python3 tools/r2_put_weights.py --dry-run     # hash + sizes only; does NOT read credentials or touch the network
  python3 tools/r2_put_weights.py               # upload everything
  python3 tools/r2_put_weights.py --only v0.1   # one version (repeatable)
"""
import argparse, hashlib, os, sys, time, datetime as dt

BUCKET = "eta-lab-results"
PREFIX = "stt-models"
CRED = os.path.expanduser("~/.claude/secrets/r2_lab_results_write")
HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 64 * 1024 * 1024

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def read_list(p):
    rows = []
    for ln in open(p):
        if not ln.strip() or ln.startswith("#"):
            continue
        c = ln.rstrip("\n").split("\t")
        c += [""] * (4 - len(c))
        rows.append(dict(version=c[0], local=c[1], key=c[2], note=c[3]))
    return rows

def client():
    import boto3
    from botocore.config import Config
    lines = [l.strip() for l in open(CRED).read().splitlines() if l.strip()]
    kid, sec, ep = lines[0], lines[1], lines[2]
    return boto3.client("s3", aws_access_key_id=kid, aws_secret_access_key=sec, endpoint_url=ep, region_name="auto",
                        config=Config(retries={"max_attempts": 8, "mode": "standard"}, s3={"addressing_style": "path"}))

def head(s3, key):
    from botocore.exceptions import ClientError
    try:
        return s3.head_object(Bucket=BUCKET, Key=key)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return None
        raise

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=os.path.join(HERE, "weights_list.tsv"))
    ap.add_argument("--out", default=os.path.join(HERE, "weights_uploaded.tsv"))
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = [r for r in read_list(a.list) if not r["local"].startswith("public:")]
    if a.only:
        rows = [r for r in rows if r["version"] in a.only]
    s3 = None
    if not a.dry_run:
        from boto3.s3.transfer import TransferConfig
        s3 = client()
        tc = TransferConfig(multipart_threshold=CHUNK, multipart_chunksize=CHUNK, max_concurrency=8, use_threads=True)
    new = not os.path.exists(a.out)
    out = open(os.devnull, "w") if a.dry_run else open(a.out, "a")  # dry-run never touches the ledger
    if new and not a.dry_run:
        out.write("# version\tr2_key\tsize\tsha256\tstatus\tutc_time\tetag\n")
    bad = 0
    for r in rows:
        path = os.path.expanduser(r["local"])
        key = "%s/%s/%s" % (PREFIX, r["version"], r["key"])
        if not os.path.isfile(path):
            print("MISSING", path); bad += 1
            out.write("\t".join([r["version"], key, "", "", "missing_local", dt.datetime.utcnow().isoformat(timespec="seconds"), ""]) + "\n"); out.flush()
            continue
        size = os.path.getsize(path)
        t0 = time.time(); sha = sha256_of(path)
        print("%s  %d bytes  sha256=%s  (%.0fs hash)" % (key, size, sha[:16], time.time() - t0), flush=True)
        status, etag = "dry_run", ""
        if not a.dry_run:
            try:
                h = head(s3, key)
                if h and h["ContentLength"] == size and h.get("Metadata", {}).get("sha256") == sha:
                    status, etag = "skipped_exists", h.get("ETag", "")
                elif h:  # never overwrite a different object under the same key
                    status, etag = "CONFLICT_exists_different", h.get("ETag", ""); bad += 1
                else:
                    s3.upload_file(path, BUCKET, key, ExtraArgs={"Metadata": {"sha256": sha}}, Config=tc)
                    h = head(s3, key)
                    ok = h and h["ContentLength"] == size and h.get("Metadata", {}).get("sha256") == sha
                    status, etag = ("uploaded_verified" if ok else "VERIFY_FAILED"), (h or {}).get("ETag", "")
                    if not ok:
                        bad += 1
            except Exception as e:  # never echo credentials; type + short message only
                status = "ERROR:" + type(e).__name__; bad += 1
                print("  error", type(e).__name__, str(e)[:200].replace(s3.meta.endpoint_url, "<endpoint>"))
        print("  ->", status, flush=True)
        out.write("\t".join([r["version"], key, str(size), sha, status, dt.datetime.utcnow().isoformat(timespec="seconds"), etag.strip('"')]) + "\n"); out.flush()
    out.close()
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
