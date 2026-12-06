"""Unit tests: 20 hand-written cases per language (en, kn, hi, te), including negatives (common words that must NOT be rewritten).
Run: venv python -B tests/test_norm.py   (no heldout data used; expectations written from the design, not from held-out output)"""
import sys,os; sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/..")
from norm import normalise as N
def run(lang,t,seg=None): return N.apply(t,lang=lang,seg_lang=seg or (lang if lang=="en" else None))
CASES={
"en":[ # (input, expected)
 ("please do a C B C test","please do a CBC test"),
 ("get an E C G done","get an ECG done"),
 ("L F T and K F T tomorrow","LFT and KFT tomorrow"),
 ("take pantoprazol every morning","take Pantoprazole every morning"),
 ("ब्लड प्रेशर टेस्ट","blood pressure test"),
 ("यू हैव टू टेक","you have to take"),
 ("ट्यूमर","tumor"),
 ("एक्स रे","x ray"),
 ("సీబీసీ చేయండి","CBC cheyamdi"),
 ("the patient has a typical cough","the patient has a typical cough"),     # negative: typical != Topical
 ("I promise to come now is the time","I promise to come now is the time"),  # negative
 ("Joseph came with joint pain","Joseph came with joint pain"),              # negative
 ("tropical fruits and hydration","tropical fruits and hydration"),          # negative
 ("nephropathy and neuropathy","nephropathy and neuropathy"),                # negative: never swap similar diagnoses
 ("pain in the knee for two days","pain in the knee for two days"),          # negative
 ("blood pressure is normal","blood pressure is normal"),                    # negative (case/spacing only)
 ("the liver function test is normal","the liver function test is normal"),  # negative: expansions are not rewritten to abbreviations
 ("I will straighten the schedule","I will straighten the schedule"),        # negative
 ("silicon valley","silicon valley"),                                        # negative
 ("sustain this and take rest","sustain this and take rest"),                # negative
],
"kn":[
 ("ಸಿಬಿಸಿ ಮಾಡಿ","CBC ಮಾಡಿ"),
 ("ಎಂ ಆರ್ ಐ ಮಾಡಿ","MRI ಮಾಡಿ"),
 ("ಎಲ್ ಡಿ ಎಲ್ ನೋಡಿ","LDL ನೋಡಿ"),
 ("ಕೊಲೊನೋಸ್ಕೋಪಿ ಮಾಡಿ","Colonoscopy ಮಾಡಿ"),
 ("ಫೆರಿಟಿನ್ ಟೆಸ್ಟ್","Ferritin ಟೆಸ್ಟ್"),
 ("ಥೈರಾಕ್ಸಿನ್ ತಗೊಳ್ಳಿ","Thyroxine ತಗೊಳ್ಳಿ"),
 ("ಮ್ಯಾಮೋಗ್ರಫಿ ಮಾಡಿಸಿ","Mammography ಮಾಡಿಸಿ"),
 ("ఈ మందు తగోళ్ళి","ಈ ಮಂದು ತಗೋಳ್ಳಿ"),                      # Telugu script in a Kannada consult -> Kannada script
 ("ಮಾತ್ರೆ ತಗೊಳ್ಳಿ","ಮಾತ್ರೆ ತಗೊಳ್ಳಿ"),                    # negative native
 ("ಕೆಲಸದ ಮೇಲೆ ಹೋಗ್ತೀನಿ","ಕೆಲಸದ ಮೇಲೆ ಹೋಗ್ತೀನಿ"),            # negative
 ("ಮಾತ್ರೆಗಳು ಇದೆ","ಮಾತ್ರೆಗಳು ಇದೆ"),                      # negative
 ("ಬೈತಿದ್ದಾನೆ ಅವನು","ಬೈತಿದ್ದಾನೆ ಅವನು"),                  # negative
 ("ಎಲ್ಲಿರೋದು ಹೇಳಿ","ಎಲ್ಲಿರೋದು ಹೇಳಿ"),                    # negative
 ("tablet ತಗೊಳ್ಳಿ","tablet ತಗೊಳ್ಳಿ"),                      # English kept Latin
 ("ಹೊಟ್ಟೆ ನೋವು ಇದೆ","ಹೊಟ್ಟೆ ನೋವು ಇದೆ"),                  # negative
 ("ಬಿಪಿ ಜಾಸ್ತಿ ಇದೆ","ಬಿಪಿ ಜಾಸ್ತಿ ಇದೆ"),                  # negative: 2-letter BP not rewritten (too short)
 ("ಊಟ ಆದ ಮೇಲೆ","ಊಟ ಆದ ಮೇಲೆ"),                            # negative
 ("ನಾಳೆ ಬನ್ನಿ","ನಾಳೆ ಬನ್ನಿ"),                              # negative
 ("ಮೂರು ದಿನ","ಮೂರು ದಿನ"),                                  # negative
 ("ಪರೀಕ್ಷೆ ಮಾಡಿ ನೋಡೋಣ","ಪರೀಕ್ಷೆ ಮಾಡಿ ನೋಡೋಣ"),            # negative
],
"hi":[
 ("सी बी सी करवाइए","CBC करवाइए"),
 ("पीसीओएस है","PCOS है"),
 ("क्रोसिन ले लीजिए","Crocin ले लीजिए"),
 ("ग्लाइकोमेट रोज़ लें","Glycomet रोज़ लें"),
 ("कोलोनोस्कोपी करवानी है","Colonoscopy करवानी है"),
 ("कॉर्टिसोल टेस्ट","Cortisol टेस्ट"),
 ("थायरोनॉर्म सुबह","Thyronorm सुबह"),
 ("ఈ దవా","ई दवा"),                                           # Telugu script in a Hindi consult -> Devanagari (transliteration of sounds)
 ("मुझे बुखार है","मुझे बुखार है"),                          # negative
 ("दवा खाने के बाद","दवा खाने के बाद"),                        # negative
 ("पेट में दर्द है","पेट में दर्द है"),                        # negative
 ("कल आइए","कल आइए"),                                         # negative
 ("खाना खाया क्या","खाना खाया क्या"),                        # negative
 ("tablet लीजिए","tablet लीजिए"),                              # Latin kept
 ("ब्लड टेस्ट करवाइए","ब्लड टेस्ट करवाइए"),                   # negative: generic words stay native
 ("सुबह शाम लेना","सुबह शाम लेना"),                          # negative
 ("दो दिन बाद","दो दिन बाद"),                                  # negative
 ("आराम करना","आराम करना"),                                    # negative
 ("गरम पानी","गरम पानी"),                                      # negative
 ("नींद नहीं आती","नींद नहीं आती"),                          # negative
],
"te":[
 ("ఈసీజీ చేయించండి","ECG చేయించండి"),
 ("ఎల్ఎఫ్టి చేయండి","LFT చేయండి"),
 ("ఫెరిటిన్ టెస్ట్","Ferritin టెస్ట్"),
 ("కొలనోస్కోపీ చేయాలి","Colonoscopy చేయాలి"),
 ("సీబీసీ చేయండి","CBC చేయండి"),
 ("ಈ ಮಂದು","ఈ మందు"),                                         # Kannada script in a Telugu consult -> Telugu script
 ("చేస్తాను రేపు","చేస్తాను రేపు"),                           # negative
 ("చూస్తాను అని చెప్పారు","చూస్తాను అని చెప్పారు"),           # negative
 ("కడుపు నొప్పి ఉంది","కడుపు నొప్పి ఉంది"),                   # negative
 ("మాత్రలు వేసుకోండి","మాత్రలు వేసుకోండి"),                  # negative
 ("రెండు రోజులు","రెండు రోజులు"),                              # negative
 ("tablet వేసుకోండి","tablet వేసుకోండి"),                    # Latin kept
 ("జ్వరం వచ్చింది","జ్వరం వచ్చింది"),                          # negative
 ("భోజనం తర్వాత","భోజనం తర్వాత"),                              # negative
 ("రేపు రండి","రేపు రండి"),                                     # negative
 ("నీళ్ళు తాగండి","నీళ్ళు తాగండి"),                            # negative
 ("ఇంటికి వెళ్ళండి","ఇంటికి వెళ్ళండి"),                       # negative
 ("బాగుంది","బాగుంది"),                                          # negative
 ("ధన్యవాదాలు","ధన్యవాదాలు"),                                    # negative
 ("ఎలా ఉంది","ఎలా ఉంది"),                                       # negative
]}
if __name__=="__main__":
    bad=0;tot=0
    for lang,cs in CASES.items():
        assert len(cs)==20,(lang,len(cs))
        for t,exp in cs:
            got=run(lang,t); tot+=1
            if got!=exp: bad+=1; print("FAIL",lang,repr(t),"->",repr(got),"expected",repr(exp))
    print("tests",tot,"failed",bad); sys.exit(1 if bad else 0)
