"""Runs in venv_xlit (IndicXlit, ai4bharat-transliteration==1.1.3, pinned). in: jsonl {w,lang}; out: jsonl {w,lang,out}. Latin word -> native script top-1."""
import sys,json,os
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
from ai4bharat.transliteration import XlitEngine
inp,outp=sys.argv[1],sys.argv[2]
rows=[json.loads(l) for l in open(inp)]
done={}
if os.path.exists(outp):
    for l in open(outp): r=json.loads(l); done[(r["w"],r["lang"])]=r["out"]
eng={}
with open(outp,"a") as f:
    for r in rows:
        k=(r["w"],r["lang"])
        if k in done: continue
        if r["lang"] not in eng: eng[r["lang"]]=XlitEngine(r["lang"],beam_width=6,src_script_type="en")
        try: o=eng[r["lang"]].translit_word(r["w"].lower(),topk=1)[r["lang"]][0].replace("‌","").replace("‍","")
        except Exception as e: o=""
        done[k]=o; f.write(json.dumps({"w":r["w"],"lang":r["lang"],"out":o},ensure_ascii=False)+"\n"); f.flush()
print("XLIT_DONE",len(done))
