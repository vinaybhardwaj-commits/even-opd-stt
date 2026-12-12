"""Round E label fusion recipes (no humans anywhere).
  medoid  : pick, per item, the member hypothesis with the lowest summed romanised CER to the other members (free).
  opus    : Claude Opus on Bedrock adjudicates the blinded member hypotheses (panel_rd.SYS prompt); --rx adds the Rx/Scribe-note
            terms as spelling context (only for Even audio; on synthetic sets the Rx IS the answer, so never use --rx there).
usage: fuse.py medoid|opus --items I --members a=F,b=G,... --out O [--rx] [--cap-usd X]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "round-d", "serve"))
import panel_rd as P

def medoid(items, members, out):
    M = {k: {r["id"]: r for r in P.rows(v)} for k, v in members.items()}
    with open(out, "w") as fo:
        for it in items:
            H = {k: (M[k].get(it["id"]) or {}).get("text") for k in M}
            H = {k: v for k, v in H.items() if v is not None}
            if not H: continue
            R = {k: P.norm(v, True).replace(" ", "") for k, v in H.items()}
            best = min(H, key=lambda k: sum(P.ed(R[k], R[j]) / max(len(R[j]), 1) for j in H if j != k))
            fo.write(json.dumps({"id": it["id"], "text": H[best], "pick": best}, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--members", required=True); ap.add_argument("--rx", action="store_true"); ap.add_argument("--cap-usd", type=float, default=60)
    a = ap.parse_args(); its = P.rows(a.items); mem = dict(kv.split("=", 1) for kv in a.members.split(",") if kv)
    mem = {k: v for k, v in mem.items() if os.path.exists(v)}
    if a.cmd == "medoid": medoid(its, mem, a.out)
    else: P.adjudicate(its, mem, a.out, a.rx, a.cap_usd)
