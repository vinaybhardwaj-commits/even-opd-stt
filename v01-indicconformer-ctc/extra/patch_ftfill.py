import os
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/")
s=open(W+"evalrun/score_v2.py").read()
s=s.replace('sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))','sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/evalrun"))')
old='''    em=[e for e in ("floor","ceiling","saaras","mini","mini_ctc_base","ft_v2_nohint","ft_v2_hint") if e in Pd]
    section("FT comparison: consults with Mini AND fine-tuned-model transcripts",ft_set,em)'''
assert old in s
s=s.replace(old,'''    em=[e for e in ("ceiling","saaras_fill","mini","mini_ctc_base","ft_v2_nohint") if e in Pd]
    assert "mini_ctc_base" in em and "saaras_fill" in em, em
    section("FT vs SAARAS_FILL: consults with Mini AND fine-tuned-model transcripts",ft_set,em)
    fs=[u for u in ft_set if meta[u]["saaras"]]
    section("FT vs SAARAS_FILL: subset with an original Saaras v4 track",fs,em)''')
import re
s=re.sub(r'(\n\s*)(if base: section\([^\n]*|if len\(uu\)>=20 and base: section\([^\n]*)', r'\1pass', s)
s=s.replace('open(V+"results_v2.md","w")','open(os.path.expanduser("~/oc/fable/sttft-v2-20261205/extra/results_ftfill.md"),"w")')
s=s.replace('open(V+"scores_v2.json","w")','open(os.path.expanduser("~/oc/fable/sttft-v2-20261205/extra/scores_ftfill.json"),"w")')
open(W+"extra/score_ftfill.py","w").write(s)
print([l for l in s.splitlines() if "section(" in l])
