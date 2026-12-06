"""Shared imports: read-only use of the prior study code (~/wt/stt-labels-v2, ~/oc/stt-compare). No bytecode is written there."""
import sys, os
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
WORK = os.path.expanduser("~/oc/fable/hint-20261204")
P3 = os.path.expanduser("~/wt/stt-labels-v2")
sys.path.insert(0, P3)
_cwd = os.getcwd()
from common import *          # cmp_form, keys, lev, study_rows, lang_of, words_of_segments, ROOT, CACHE
from score2 import entities, tmatch, v2_found, aliases   # scorer v2 (unchanged)
from commonwords import heard_terms
os.chdir(_cwd)
def load_rx(u):
    with open(f"{CACHE}/rx_{u}.json") as f: return json.load(f)
def load_cm_words(u):
    p = f"{ROOT}/out/saaras-v4-codemix/{u}.json"
    return words_of_segments(json.load(open(p)).get("segments") or [])
def unique_entities(u):
    seen = set(); ue = []
    for e in entities(u):
        k = tuple(sorted(e))
        if k not in seen: seen.add(k); ue.append(e)
    return ue
