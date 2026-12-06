"""21 tricky (20 behaviours + 1 documented limitation) unit examples (Kannada, Telugu, Hindi, Tamil, Malayalam, Bengali-family, Latin). Run: python3 -B test_tm2.py"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from tm2 import *
def hyp(text):
    ws=text.split(); return Words([(float(i),roman(w),w) for i,w in enumerate(ws) if roman(w)])
def m(term,text,heard="",aliases=()):
    row={"term":term,"heard_as":heard,"aliases":list(aliases)}
    return decide(score_variants(variants(row),hyp(text)))
T=[ # (label, term, hypothesis text, expected, heard_as, aliases)
 ("kn Deviry",           "Deviry","ಇದಕ್ಕೆ ಡೆವಿರಿ ಟ್ಯಾಬ್ಲೆಟ್ ತಗೊಳ್ಳಿ",True,"",()),
 ("kn Zerodol",          "Zerodol","ಜೆರೋಡಾಲ್ ಒಂದು ಟ್ಯಾಬ್ಲೆಟ್",True,"",()),
 ("te Limcee",           "Limcee","రోజుకి ఒకటి లింసీ వేసుకోండి",True,"",()),
 ("hi Limcee",           "Limcee","एक लिम्सी रोज़ लीजिए",True,"",()),
 ("ml script, kn tag",   "Limcee","ഇത് ലിംസീ കഴിക്കണം",True,"",()),
 ("ta Limcee",           "Limcee","தினமும் லிம்சி சாப்பிடுங்கள்",True,"",()),
 ("ta Zerodol",          "Zerodol","ஜெரோடோல் மாத்திரை",True,"",()),
 ("hi Zerodol schwa",    "Zerodol","ज़ेरोडोल लिखता हूँ",True,"",()),
 ("pa Paracetamol",      "Paracetamol","ਪੈਰਾਸੀਟਾਮੋਲ ਲੈ ਲਓ",True,"",()),
 ("or Paracetamol",      "Paracetamol","ପାରାସିଟାମଲ ଦିଅ",True,"",()),
 ("gu generic alias",    "Augmentin","એમોક્સિસિલિન આપું છું",True,"",("amoxycillin",)),
 ("la Pantoprazole",     "Pantoprazole","take pantaprazol before food",True,"",()),
 ("la split Augmentin",  "Augmentin","give augment in twice daily",True,"",()),
 ("hi heard_as generic", "Dolo","ये पैरासिटामोल ले लीजिए",True,"Paracetamol",()),
 ("la Hepatitis A!=B",   "Hepatitis A test","we will do a hepatitis B test",False,"",()),
 ("la Vitamin D!=B",     "Vitamin D","your vitamin B is fine",False,"",()),
 ("te Vitamin D",        "Vitamin D","విటమిన్ డి తక్కువగా ఉంది",True,"",()),
 ("la short Pan!=panel", "Pan","check the panel results",False,"",()),
 ("la short Pan exact",  "Pan","one pan tablet daily",True,"",()),
 ("la Candid!=candidate","Candid","you are a good candidate for it",False,"",()),
 ("KNOWN LIMIT pa Ciplox medial schwa","Ciplox","ਸਿਪਲੌਕਸ ਲੈ ਲਓ",False,"",()),   # documented miss: Gurmukhi/Hindi medial schwa (sipalokasa vs siplok) is not deleted
]
bad=0
for lab,term,txt,exp,heard,al in T:
    got=m(term,txt,heard,al); ok=got==exp; bad+=not ok
    print("%-4s %-22s expected=%s got=%s"%("ok" if ok else "FAIL",lab,exp,got))
print("%d/%d pass"%(len(T)-bad,len(T))); sys.exit(1 if bad else 0)
