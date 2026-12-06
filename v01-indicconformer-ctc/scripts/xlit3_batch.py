"""venv_xlit. in: jsonl {w,lang}; out: jsonl {w,lang,outs:[top-3 native forms]} (resumable). The lattice later picks the form the audio supports."""
import sys,json,os
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
from ai4bharat.transliteration import XlitEngine
inp,outp=sys.argv[1],sys.argv[2]; rows=[json.loads(l) for l in open(inp)]; done=set()
if os.path.exists(outp):
    for l in open(outp): r=json.loads(l); done.add((r["w"],r["lang"]))
eng={}
with open(outp,"a") as f:
    for r in rows:
        k=(r["w"],r["lang"])
        if k in done: continue
        if r["lang"] not in eng: eng[r["lang"]]=XlitEngine(r["lang"],beam_width=8,src_script_type="en")
        try: o=[x.replace("‌","").replace("‍","") for x in eng[r["lang"]].translit_word(r["w"].lower(),topk=3)[r["lang"]]]
        except Exception: o=[]
        f.write(json.dumps({"w":r["w"],"lang":r["lang"],"outs":o},ensure_ascii=False)+"\n"); f.flush()
print("XLIT3_DONE")
