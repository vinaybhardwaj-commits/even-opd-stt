"""Numbers in native script (kn/hi/te) so digit rows are KEPT. F8: two spoken forms per number, the audio picks per utterance (align_score.py, CTC lattice score):
  native  : idiomatic native words  (kn 500 ಐನೂರು, te 500 ఐదు వందలు, te 1000 వెయ్యి, hi 500 पाँच सौ ...)
  english : the English number words transliterated into the native script (kn 500 ಫೈವ್ ಹಂಡ್ರೆಡ್): doses and counts are often spoken in English.
Word source for native numbers < 100: the router's number-word lexicon (data/eta_number_words.py, copied read-only from the Mini, md5 b9885e7ea0287b79a8b3b45fb5ed45f5), every generated word checked
against it. The fused / inflected hundreds and thousands forms (ಐನೂರು, ఐదు వందల, ...) are explicit constants below: the router lexicon is a loop-guard list and does not carry them (reported in the table, not checked).
Coverage 0..99999 and decimals ('2.5' = two point five); leading-zero or >5-digit strings (phone / id) are NOT spelled: the caller drops the row (counted)."""
import os,sys,re,unicodedata
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data"))
from eta_number_words import NUMBER_WORDS
HI=("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()
assert len(HI)==100
KN_ONES="ಸೊನ್ನೆ ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು ಹತ್ತು ಹನ್ನೊಂದು ಹನ್ನೆರಡು ಹದಿಮೂರು ಹದಿನಾಲ್ಕು ಹದಿನೈದು ಹದಿನಾರು ಹದಿನೇಳು ಹದಿನೆಂಟು ಹತ್ತೊಂಬತ್ತು".split()
KN_TENS={2:"ಇಪ್ಪತ್ತು",3:"ಮೂವತ್ತು",4:"ನಲವತ್ತು",5:"ಐವತ್ತು",6:"ಅರವತ್ತು",7:"ಎಪ್ಪತ್ತು",8:"ಎಂಬತ್ತು",9:"ತೊಂಬತ್ತು"}
KN_MATRA={"ಅ":"","ಆ":"ಾ","ಇ":"ಿ","ಈ":"ೀ","ಉ":"ು","ಊ":"ೂ","ಋ":"ೃ","ಎ":"ೆ","ಏ":"ೇ","ಐ":"ೈ","ಒ":"ೊ","ಓ":"ೋ","ಔ":"ೌ"}
def kn_join(stem,w):
    s=stem[:-1] if stem.endswith("ು") else stem
    return s+KN_MATRA[w[0]]+w[1:] if w[0] in KN_MATRA else s+w
KN_HUND={1:"ನೂರು",2:"ಇನ್ನೂರು",3:"ಮುನ್ನೂರು",4:"ನಾನೂರು",5:"ಐನೂರು",6:"ಆರುನೂರು",7:"ಏಳುನೂರು",8:"ಎಂಟುನೂರು",9:"ಒಂಬೈನೂರು"}
KN_HUND_REM={1:"ನೂರ",2:"ಇನ್ನೂರ",3:"ಮುನ್ನೂರ",4:"ನಾನೂರ",5:"ಐನೂರ",6:"ಆರುನೂರ",7:"ಏಳುನೂರ",8:"ಎಂಟುನೂರ",9:"ಒಂಬೈನೂರ"}
TE_ONES="సున్నా ఒకటి రెండు మూడు నాలుగు ఐదు ఆరు ఏడు ఎనిమిది తొమ్మిది పది పదకొండు పన్నెండు పదమూడు పద్నాలుగు పదిహేను పదహారు పదిహేడు పద్దెనిమిది పంతొమ్మిది".split()
TE_TENS={2:"ఇరవై",3:"ముప్పై",4:"నలభై",5:"యాభై",6:"అరవై",7:"డెబ్బై",8:"ఎనభై",9:"తొంభై"}
def below100(n,lang):
    if lang=="hi": return [HI[n]]
    if lang=="kn":
        if n<20: return [KN_ONES[n]]
        t,o=divmod(n,10); return [KN_TENS[t]] if o==0 else [kn_join(KN_TENS[t],KN_ONES[o])]
    if lang=="te":
        if n<20: return [TE_ONES[n]]
        t,o=divmod(n,10); return [TE_TENS[t]] if o==0 else [TE_TENS[t],TE_ONES[o]]
    raise KeyError(lang)
def hundreds(h,rem,lang):
    """h in 1..9 hundreds, rem 0..99 remainder -> words"""
    if lang=="hi": return below100(h,lang)+["सौ"]+(below100(rem,lang) if rem else [])
    if lang=="kn":
        if rem==0: return [KN_HUND[h]]
        return [KN_HUND_REM[h]]+below100(rem,lang)
    if lang=="te":
        if h==1: return (["వంద"] if rem==0 else ["నూట"]+below100(rem,lang))
        return below100(h,lang)+(["వందలు"] if rem==0 else ["వందల"]+below100(rem,lang))
def thousands(th,rest,lang):
    """th in 1..99 thousands, rest 0..999"""
    if lang=="te":
        w=["వెయ్యి"] if th==1 else below100(th,lang)+(["వేలు"] if rest==0 else ["వేల"])
        if th==1 and rest: w=["వెయ్యి"]
    elif lang=="kn": w=below100(th,lang)+["ಸಾವಿರ"]
    else: w=below100(th,lang)+["हज़ार"]
    if rest: w+=(hundreds(rest//100,rest%100,lang) if rest>=100 else below100(rest,lang))
    return w
def native_int(n,lang):
    if n<100: return below100(n,lang)
    if n<1000: return hundreds(n//100,n%100,lang)
    return thousands(n//1000,n%1000,lang)
EN_ONES="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
EN_TENS="_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_WORDS=sorted(set(EN_ONES+[w for w in EN_TENS if w!="_"]+["hundred","thousand","point"]))

# English number words as Indian speakers say them, in native script (hand-written: IndicXlit spells by letters, e.g. one -> ఓనే, so it is only a fallback for other words)
_EN="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand point".split()
_HI="ज़ीरो वन टू थ्री फोर फाइव सिक्स सेवन एट नाइन टेन इलेवन ट्वेल्व थर्टीन फोर्टीन फिफ्टीन सिक्सटीन सेवेंटीन एटीन नाइनटीन ट्वेंटी थर्टी फोर्टी फिफ्टी सिक्सटी सेवेंटी एटी नाइनटी हंड्रेड थाउज़ेंड पॉइंट".split()
_KN="ಜೀರೋ ಒನ್ ಟೂ ಥ್ರೀ ಫೋರ್ ಫೈವ್ ಸಿಕ್ಸ್ ಸೆವೆನ್ ಎಯ್ಟ್ ನೈನ್ ಟೆನ್ ಎಲೆವೆನ್ ಟ್ವೆಲ್ವ್ ಥರ್ಟೀನ್ ಫೋರ್ಟೀನ್ ಫಿಫ್ಟೀನ್ ಸಿಕ್ಸ್ಟೀನ್ ಸೆವೆನ್ಟೀನ್ ಎಯ್ಟೀನ್ ನೈನ್ಟೀನ್ ಟ್ವೆಂಟಿ ಥರ್ಟಿ ಫೋರ್ಟಿ ಫಿಫ್ಟಿ ಸಿಕ್ಸ್ಟಿ ಸೆವೆಂಟಿ ಎಯ್ಟಿ ನೈನ್ಟಿ ಹಂಡ್ರೆಡ್ ಥೌಸಂಡ್ ಪಾಯಿಂಟ್".split()
_TE="జీరో వన్ టూ త్రీ ఫోర్ ఫైవ్ సిక్స్ సెవెన్ ఎయిట్ నైన్ టెన్ ఎలెవెన్ ట్వెల్వ్ థర్టీన్ ఫోర్టీన్ ఫిఫ్టీన్ సిక్స్టీన్ సెవెన్టీన్ ఎయిటీన్ నైన్టీన్ ట్వెంటీ థర్టీ ఫోర్టీ ఫిఫ్టీ సిక్స్టీ సెవెంటీ ఎయిటీ నైన్టీ హండ్రెడ్ థౌజండ్ పాయింట్".split()
assert len(_EN)==len(_HI)==len(_KN)==len(_TE)
EN_NATIVE={"hi":dict(zip(_EN,_HI)),"kn":dict(zip(_EN,_KN)),"te":dict(zip(_EN,_TE))}
def english_int(n):
    if n<20: return [EN_ONES[n]]
    if n<100: return [EN_TENS[n//10]]+([EN_ONES[n%10]] if n%10 else [])
    if n<1000: return [EN_ONES[n//100],"hundred"]+(english_int(n%100) if n%100 else [])
    return english_int(n//1000)+["thousand"]+(english_int(n%1000) if n%1000 else [])
def parse(tok):
    m=re.fullmatch(r"(\d+)(?:\.(\d+))?",tok)
    if not m: return None
    a,b=m.group(1),m.group(2)
    if len(a)>5 or (len(a)>1 and a[0]=="0") or (b and len(b)>3): return None
    return int(a),b
def native_words(tok,lang):
    p=parse(tok)
    if p is None: return None
    a,b=p; w=native_int(a,lang)
    if b: w=w+["point"]+[x for d in b for x in below100(int(d),lang)]
    chk=[x for x in w if x!="point" and len(x)>0]
    # base words (< 100 forms) must be known to the router lexicon; fused hundreds/thousands forms are explicit constants
    fused=set(KN_HUND.values())|set(KN_HUND_REM.values())|{"वंद"}
    for x in chk:
        if x in NUMBER_WORDS or x in fused or x in ("సౌ",): continue
        if lang=="kn" and x in ("ಸಾವಿರ",): continue
        return None
    return w
def english_words(tok):
    p=parse(tok)
    if p is None: return None
    a,b=p; w=english_int(a)
    if b: w=w+["point"]+[EN_ONES[int(d)] for d in b]
    return w
NUM=re.compile(r"\d+(?:\.\d+)?")
def ascii_digits(s):
    return "".join(str(unicodedata.digit(c)) if (not c.isascii() and unicodedata.digit(c,None) is not None) else c for c in s)
def ph(i):                     # placeholder token for slot i: letters only so clean() keeps it
    s="";i+=1
    while i: i,r=divmod(i-1,26); s=chr(65+r)+s
    return "NQ"+s+"QN"
PH=re.compile(r"NQ[A-Z]+QN")
def ph_index(tok):
    s=tok[2:-2]; n=0
    for c in s: n=n*26+ord(c)-64
    return n-1
def spell_text(text,lang):
    """-> (text with every number replaced by a placeholder word, slots [{'native':[words],'english':[words]}], ok). ok=False if any number cannot be spelled (row dropped + counted)."""
    text=ascii_digits(text); slots=[]; ok=[True]
    def sub(m):
        nw=native_words(m.group(0),lang); ew=english_words(m.group(0))
        if nw is None or ew is None: ok[0]=False; return " "
        slots.append({"native":nw,"english":ew}); return " "+ph(len(slots)-1)+" "
    return re.sub(r"\s+"," ",NUM.sub(sub,text)).strip(),slots,ok[0]
if __name__=="__main__":
    import collections
    bad=collections.Counter(); tot=0
    for lang in ("hi","kn","te"):
        for n in list(range(0,1000))+list(range(1000,100000,37)):
            tot+=1
            if native_words(str(n),lang) is None: bad[lang]+=1
    print("numwords selftest: tested",tot,"unspellable",dict(bad))
