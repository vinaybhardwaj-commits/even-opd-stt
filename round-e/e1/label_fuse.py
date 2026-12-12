"""E1 teleconsult label fusion (lite-cheap). Members: g38f, gt1 (box), omni, indic (+parrot if it passes its gate) from Modal.
Gate: if romanised CER(g38f, gt1) <= AGREE and omni is within OMNI of the closer one -> medoid of members (no Opus).
Else -> Opus adjudication (blinded; Rx drug/test names from the Meet->Rx join as spelling context only).
Label builder drug gate: an Rx drug that appears in the label but in no member hypothesis is dropped (never observed in E0; kept as a guard).
Writes tc/lab/labels.jsonl rows {id, cid, lang, text (native), text_rom (uroman copy), how, members}. Loops forever."""
import json, os, sys, time, csv, re, glob, subprocess
sys.path.insert(0, "/workspace/round-e/repo/round-e/panel"); sys.path.insert(0, "/workspace/round-d/repo/round-d/serve")
import panel_rd as P
from fuse import medoid
AGREE, OMNI = 0.10, 0.25
B = "/workspace/round-e/tc"; L = B + "/lab"
csv.field_size_limit(10**8)
RX = {}
def load_rx():
    if RX or not os.path.exists("/workspace/handoff/tc_meet_rx.csv"): return
    for r in csv.DictReader(open("/workspace/handoff/tc_meet_rx.csv")):
        try: lines = json.loads(r["rx_lines"]) if r["rx_lines"] else []
        except Exception: lines = []
        drugs = sorted({(x.get("drug") or "").strip() for x in lines if x.get("drug")} | {(x.get("generic") or "").strip() for x in lines if x.get("generic") and len(x.get("generic")) < 40})
        tests = [t.strip() for t in re.split(r"[;,\n]", r.get("tests") or "") if t.strip()]
        RX[r["meet_code"]] = {"drugs": [d for d in drugs if d], "tests": tests}
def rows(p): return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
def cer(a, b):
    a, b = P.norm(a or "", True).replace(" ", ""), P.norm(b or "", True).replace(" ", "")
    return P.ed(a, b) / max(len(a), len(b), 1)
def pull():
    os.makedirs(B + "/gpu/out", exist_ok=True)
    subprocess.run("source /workspace/round-e/env.sh >/dev/null; modal volume get --force grokbot-round-e /out " + B + "/gpu/ >/dev/null 2>&1", shell=True, executable="/bin/bash")
def gpu_texts(member):
    d = {}
    for f in glob.glob(f"{B}/gpu/out/tc_*_{member}.jsonl"):
        for r in rows(f): d[r["id"]] = r.get("text")
    return d
while True:
    load_rx(); pull()
    ch = {r["id"]: r for r in rows(B + "/chunks.jsonl")}
    items = {}
    for f in glob.glob(B + "/gpu/items_*.jsonl"):
        for r in rows(f): items[r["id"]] = r
    G = {m: {r["id"]: r.get("text") for r in rows(f"{L}/tc_{m}.jsonl")} for m in ("g38f", "gt1")}
    for m in ("omni", "indic", "parrot"): G[m] = gpu_texts(m)
    done = {r["id"] for r in rows(L + "/labels.jsonl")} | {r["id"] for r in rows(L + "/opus_pending.jsonl")}
    ready = [i for i in items if i not in done and G["g38f"].get(i) is not None and G["gt1"].get(i) is not None and (i in G["parrot"] or i in G["omni"])
             and (items[i]["lang"] == "en" or i in G["indic"])]
    easy, hard = [], []
    for i in ready:
        a, b = G["g38f"][i], G["gt1"][i]; o = G["parrot"].get(i) if i in G["parrot"] else G["omni"].get(i)
        if not (a or b): easy.append((i, "empty")); continue
        c = cer(a, b)
        (easy if c <= AGREE and min(cer(o, a), cer(o, b)) <= OMNI else hard).append((i, round(c, 3)))
    out = []
    if easy:
        tmp = L + "/tmp_easy.jsonl"
        its = [{"id": i} for i, _ in easy]
        mem = {}
        for m in ("g38f", "gt1", "omni", "indic", "parrot"):
            f = f"{L}/tmp_{m}.jsonl"; open(f, "w").writelines(json.dumps({"id": i, "text": G[m][i]}, ensure_ascii=False) + "\n" for i, _ in easy if G[m].get(i) is not None); mem[m] = f
        medoid(its, mem, tmp)
        for r in rows(tmp): out.append({"id": r["id"], "text": r["text"], "how": "medoid:" + r["pick"]})
    if hard:
        its = []
        for i, c in hard:
            cid = ch[i]["cid"] if i in ch else ""; meet = ch.get(i, {}).get("meet", "")
            its.append({"id": i, "lang": items[i]["lang"], "rx": RX.get(meet, {})})
        mem = {}
        for m in ("g38f", "gt1", "omni", "indic", "parrot"):
            f = f"{L}/tmp_h_{m}.jsonl"; open(f, "w").writelines(json.dumps({"id": i, "text": G[m][i]}, ensure_ascii=False) + "\n" for i, _ in hard if G[m].get(i) is not None); mem[m] = f
        mem = {k: v for k, v in mem.items() if os.path.getsize(v) > 0}
        tmpo = L + "/tmp_opus.jsonl"
        if os.path.exists(tmpo): os.remove(tmpo)
        P.adjudicate(its, mem, tmpo, True, 6000)
        for r in rows(tmpo):
            if r.get("text") is None: continue
            hyps = [G[m].get(r["id"]) or "" for m in ("g38f", "gt1", "omni", "indic", "parrot")]
            meet = ch.get(r["id"], {}).get("meet", ""); txt = r["text"]; dropped = []
            for d in RX.get(meet, {}).get("drugs", []):
                if len(d) >= 4 and P.term_hit(d, txt) and not any(P.term_hit(d, h) for h in hyps): dropped.append(d)
            out.append({"id": r["id"], "text": txt, "how": "opus", "rx_heard": r.get("rx_heard", []), "rx_inserted_flag": dropped})
    with open(L + "/labels.jsonl", "a") as fo:
        for r in out:
            c = ch.get(r["id"], {}); r.update({"cid": c.get("cid"), "lang": items[r["id"]]["lang"], "dur": c.get("dur"), "date": c.get("date"), "meet": c.get("meet")})
            r["text_rom"] = P.roman(r["text"] or "") if r["lang"] in ("hi", "kn", "te") else r["text"]
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    if out: print(time.strftime("%H:%M"), "labelled", len(out), "easy", len(easy), "opus", len(hard), flush=True)
    time.sleep(300 if not out else 30)
