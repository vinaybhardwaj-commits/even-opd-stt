"""E1 spend tracker (hard cap USD 6,700). Sums panel ledger (Gemini/Opus/Parrot-free) + Sarvam ledger since E1 start, + Modal billing for
grokbot-round-e* apps since E1 start. Writes /workspace/round-e/SPEND.md and SPEND.json. Exit 3 if >= 95% of cap."""
import json, collections, os, subprocess, datetime, sys
CAP = 6700.0; T0 = "2026-12-12T07:16"; L = "/workspace/round-e/logs/"
p = collections.Counter()
for l in open(L + "panel-ledger.jsonl"):
    d = json.loads(l)
    if d.get("ts", "") >= T0: p[d.get("member")] += d.get("usd", 0) or 0
inr = 0.0
if os.path.exists(L + "sarvam-ledger.jsonl"):
    for l in open(L + "sarvam-ledger.jsonl"):
        d = json.loads(l)
        if d.get("status") == "ok" and str(d.get("ts", "")) >= T0: inr += float(d.get("inr", 0))
modal = 0.0; mrows = {}
try:
    env = dict(os.environ, PATH=os.path.expanduser("~/.local/bin") + ":" + os.environ.get("PATH", ""))
    days = ["2026-12-12"]; today = datetime.date.today()
    out = subprocess.run(["modal", "billing", "report", "--for", "today", "-r", "h", "--tz", "local", "--json"], capture_output=True, text=True, env=env, timeout=120).stdout
    for r in json.loads(out or "[]"):
        if "round-e" in r.get("description", "") and str(r.get("interval_start", "")) >= "2026-12-12T06:30":
            modal += float(r["cost"]); mrows[r["description"]] = mrows.get(r["description"], 0) + float(r["cost"])
except Exception as e:
    mrows["error"] = str(e)[:100]
gem = sum(v for k, v in p.items() if k and k[0] == "g"); opus = p.get("opus", 0) + p.get("sonnet", 0); sar = inr / 84
tot = gem + opus + sar + modal
J = {"updated": datetime.datetime.now().isoformat(timespec="minutes"), "cap_usd": CAP, "total_usd": round(tot, 2), "vertex_gemini_usd": round(gem, 2),
     "bedrock_opus_usd": round(opus, 2), "sarvam_usd": round(sar, 2), "modal_usd": round(modal, 2), "modal_by_app": {k: round(v, 2) if isinstance(v, float) else v for k, v in mrows.items()},
     "by_member": {k: round(v, 2) for k, v in p.items()}}
json.dump(J, open("/workspace/round-e/SPEND.json", "w"), indent=1)
open("/workspace/round-e/SPEND.md", "w").write(f"""# Round E - E1 spend (hard cap USD {CAP:,.0f}; started 2026-12-12 07:16 IST)
Updated {J['updated']} IST
| item | USD |
|---|---|
| Vertex Gemini | {gem:,.2f} |
| Bedrock Opus | {opus:,.2f} |
| Sarvam | {sar:,.2f} |
| Modal (grokbot-round-e*) | {modal:,.2f} |
| **Total** | **{tot:,.2f}** ({100*tot/CAP:.1f}% of cap) |
""")
print(json.dumps(J))
sys.exit(3 if tot >= 0.95 * CAP else 0)
