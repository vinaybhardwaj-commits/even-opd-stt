import os,sys; sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-20261205/scripts"))
from numwords import spell_text
for t in ("100","200","500","650","1000","1500","2.5","0.5","7.8","120/80","1-0-1","10 days","5000","05","98.6"):
    print(repr(t),"|",[" ".join(spell_text(t,l)[0].split())+("" if spell_text(t,l)[1] else " [UNSPELLABLE]") for l in ("kn","hi","te")])
