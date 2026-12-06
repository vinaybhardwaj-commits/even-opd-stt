"""Unit test for the vowel-sign fix. Run from the sttft-v3 dir: python3 -B tests/test_vowel_signs.py   (exit 0 = pass).
Proves the test has teeth: the same checks are also run against the OLD regexes and MUST fail there."""
import os,sys,re
sys.dont_write_bytecode=True
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,D+"/scripts")
import indic_text as IT,cer
KN="ಭಾಷೆ"                    # Kannada bha + aa-sign + sha + e-sign
KN_E="ಭಾಷೇ"                  # same with ee-sign (vowel-sign-only difference)
KN2="ಕನ್ನಡ"             # Kannada ka na VIRAMA na da
TE="సినారస్"   # Telugu si(i-sign) na aa-sign ra sa VIRAMA
HI="कितना"              # Devanagari ki(i-sign) ta na aa-sign
HI2="कीतना"             # kii (ii-sign): differs from HI only by a vowel sign
DANDA="।"
def OLD_norm(s): return re.sub(r"\s+"," ",re.sub(r"[^\w\s]"," ",(s or "").lower())).strip()
OLD_WORD=re.compile(r"[^\W\d_]+",re.U)
def OLD_tkey(t): return re.sub(r"[^\w]","",t)
def OLD_cer(r,h):
    a=OLD_norm(r).replace(" ",""); b=OLD_norm(h).replace(" ","")
    return cer.lev(a,b)/max(1,len(a))
def checks(norm,words,tkey,cer_fn):
    res=[]
    for w in (KN,KN2,TE,HI):
        e=w.encode("unicode_escape").decode()
        res+= [("norm keeps "+e,norm(w)==w),("tkey keeps "+e,tkey(w)==w),("word split keeps one word "+e,words(w)==[w])]
    res.append(("norm strips punctuation, keeps marks",norm("%s, %s."%(KN,HI))==KN+" "+HI))
    res.append(("norm strips danda",norm(HI+DANDA+" "+HI)==HI+" "+HI))
    res.append(("tkey strips punctuation, keeps marks",tkey(KN+",")==KN))
    res.append(("sentence splits into its 3 words",words("%s %s %s"%(KN,TE,HI))==[KN,TE,HI]))
    res.append(("CER sees Kannada vowel-sign-only substitution",cer_fn(KN,KN_E)>0))
    res.append(("CER sees Devanagari vowel-sign-only substitution",cer_fn(HI,HI2)>0))
    res.append(("CER sees a missing virama",cer_fn(KN2,KN2.replace("್",""))>0))
    res.append(("CER of identical native text is 0",cer_fn(KN+" "+TE,KN+" "+TE)==0))
    return res
new=checks(cer.norm,IT.WORD.findall,IT.strip_punct,cer.cer)
old=checks(OLD_norm,OLD_WORD.findall,OLD_tkey,OLD_cer)
bn=[n for n,ok in new if not ok]; bo=[n for n,ok in old if not ok]
print("NEW code : %d checks, %d failed"%(len(new),len(bn)),bn)
print("OLD regex: %d checks, %d failed (must be >0), e.g. %s"%(len(old),len(bo),bo[:3]))
src=lambda f: open(D+"/scripts/"+f).read()
g=[("cer.py has no old [^\\w\\s]","[^\\w\\s]" not in src("cer.py") and "indic_text" in src("cer.py")),
   ("build_windows.py has no old [^\\W\\d_]+","[^\\W\\d_]+" not in src("build_windows.py").replace("# v0.2: marks (vowel signs, viramas) are word characters; the old [^\\W\\d_]+ cut native words at every matra","")),
   ("merge_windows.py tkey uses strip_punct",'re.sub(r"[^\\w]","",t)' not in src("merge_windows.py").split("# v0.2")[0] and "strip_punct(t)" in src("merge_windows.py"))]
for n,ok in g: print(("ok   " if ok else "FAIL ")+n)
assert not bn,"new code fails"; assert bo,"test has no teeth: old regexes pass"; assert all(ok for _,ok in g)
print("TEST PASS: new code passes %d/%d, old regexes fail %d/%d"%(len(new),len(new),len(bo),len(old)))
