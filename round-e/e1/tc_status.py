import json, collections, subprocess, time, os, sys
os.chdir("/workspace/round-e")
L=[json.loads(l) for l in open("tc/lab/labels.jsonl")]; c=[json.loads(l) for l in open("tc/chunks.jsonl")]; d=sum(1 for l in open("tc/downloaded.jsonl") if l.strip())
sp=json.loads(subprocess.run(["python3","spend_e1.py"],capture_output=True,text=True).stdout or "{}")
how=collections.Counter(x["how"].split(":")[0] for x in L); lang=collections.Counter(x["lang"] for x in L)
lh=sum(x.get("dur") or 0 for x in L)/3600
line=f"- {time.strftime('%H:%M')} STATUS: {d} files downloaded; {sum(x['dur'] for x in c)/3600:.1f} h chunked; {lh:.1f} h labelled ({dict(how)}; {dict(lang)}); E1 spend USD {sp.get('total_usd')} (Gemini {sp.get('vertex_gemini_usd')}, Bedrock {sp.get('bedrock_opus_usd')}, Modal {sp.get('modal_usd')}, Sarvam {sp.get('sarvam_usd')})"
print(line)
if "--log" in sys.argv: open("PROGRESS.md","a").write(line+"\n")
