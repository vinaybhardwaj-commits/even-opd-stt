import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "serve"))
import pytest
from numfmt import normalize as N

@pytest.mark.parametrize("src,want", [
    # lost decimals (the v0.6 failure: 8 of 16 decimal doses)
    ("Continue Clonazepam 0 5mg OD", "Continue Clonazepam 0.5 mg OD"),
    ("Clonazepam 0 5 mg at night", "Clonazepam 0.5 mg at night"),
    ("Clonazepam 0, 5 mg", "Clonazepam 0.5 mg"),
    ("Glimepiride 2 5mg", "Glimepiride 2.5 mg"),
    ("zero point five mg", "0.5 mg"),
    ("0 point 25 mg", "0.25 mg"),
    ("Clonazepam0.5 MG", "Clonazepam0.5 mg"),
    # unit spacing / canonical units
    ("Take Metformin 500mg BD", "Take Metformin 500 mg BD"),
    ("Thyronorm 50MCG daily", "Thyronorm 50 mcg daily"),
    ("Azithral 500 milligrams", "Azithral 500 mg"),
    ("syrup 5ml twice", "syrup 5 ml twice"),
    # english number words in numeric context
    ("dolo six fifty mg", "dolo 650 mg"),
    ("five hundred mg", "500 mg"),
    ("for five days", "for 5 days"),
    ("twenty five mg", "25 mg"),
    ("two tablets", "2 tablets"),
    ("come back in two or three weeks", "come back in 2 or 3 weeks"),
    ("दो या तीन दिन", "2 या 3 दिन"),
    # schedules
    ("Montelukast 10mg 101 after food", "Montelukast 10 mg 1-0-1 after food"),
    ("take it 1 0 1", "take it 1-0-1"),
    ("one zero one after food", "1-0-1 after food"),
    # Hindi / Kannada / Telugu
    ("पाँच दिन तक लीजिए", "5 दिन तक लीजिए"),
    ("दिन में दो बार", "दिन में 2 बार"),
    ("पाँच सौ mg", "500 mg"),
    ("ಐದು ದಿನ ತಗೊಳ್ಳಿ", "5 ದಿನ ತಗೊಳ್ಳಿ"),
    ("ಐನೂರು mg ಮಾತ್ರೆ", "500 mg ಮಾತ್ರೆ"),
    ("ಸೊನ್ನೆ ದಶಮಾಂಶ ಐದು mg", "0.5 mg"),
    ("రెండు రోజులు వాడండి", "2 రోజులు వాడండి"),
    ("ఐదు వందల mg", "500 mg"),
    ("Dolo ६५० mg", "Dolo 650 mg"),
    ("೫೦೦ mg", "500 mg"),
])
def test_cases(src, want):
    assert N(src) == want

@pytest.mark.parametrize("src", [
    # articles / prose must survive
    "one of the patients said", "ek baat bataiye", "एक बात बताइए", "ಒಂದು ಮಾತು ಹೇಳಿ", "ఒక మాట చెప్పండి",
    "fever was 101 yesterday", "BP 120 by 80", "HbA1c is high", "we will see in some weeks",
    "", "ok",
])
def test_untouched(src):
    assert N(src) == src

def test_idempotent():
    for s in ["Clonazepam 0 5mg 101", "five hundred mg for five days", "ಐದು ದಿನ", "पाँच सौ mg दिन में दो बार"]:
        assert N(N(s)) == N(s)

def test_no_decimal_lost_on_tts_style():
    # every decimal dose in the torture TTS Rx set is 0.5 or 0.4; v0.6 wrote "0 5mg"
    for v in ("0 5mg", "0 4mg", "0 5 mg"):
        assert "0." in N("Clonazepam " + v)
