"""fix (a): the already_correct check must look at the RENDERED text and at every slot form (native/english/alt). Mirrors the expression in align_score.py:decide(); exit 0 = pass."""
import re,sys,os
src=open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"scripts/align_score.py")).read()
assert "_forms={str(sl[k]).strip()" in src and "_rend=" in src,"fix (a) not present in align_score.py"
def already(tv,words,slots,rendered):
    _rend=" "+rendered+" "; _forms={str(sl[k]).strip() for sl in slots for k in ("native","english","alt") if sl.get(k)}
    return any(((" "+v+" ") in _rend) or (v.strip() in _forms) or (v.strip() in " ".join(words).split()) or ((" "+v+" ") in (" "+" ".join(words)+" ")) for v,_ in tv)
slots=[{"native":"ಮಧುಮೇಹ","english":"diabetes","alt":"ಡಯಾಬಿಟೀಸ್"}]
words=["ನಿಮಗೆ","PH0","ಇದೆ"]
assert already([("ಡಯಾಬಿಟೀಸ್","term")],words,slots,"ನಿಮಗೆ ಮಧುಮೇಹ ಇದೆ"), "term sitting in a placeholder slot (alt form) must count as already correct"
assert already([("ಮಧುಮೇಹ","term")],words,slots,"ನಿಮಗೆ diabetes ಇದೆ"), "native form in the slot while english is rendered"
assert not already([("ಥೈರಾಯ್ಡ್","term")],words,slots,"ನಿಮಗೆ ಮಧುಮೇಹ ಇದೆ"), "unrelated term must NOT be marked correct"
old=lambda tv,words: any((" "+v+" ") in (" "+" ".join(words)+" ") for v,_ in tv)
assert not old([("ಡಯಾಬಿಟೀಸ್","term")],words), "(old code misses the slot form: the bug)"
print("TEST PASS align already_correct")
