"""Shared Indic-safe text helpers (v0.2 fix for the Python backslash-w bug).
In Python, \w matches letters and digits only. Indic vowel signs and viramas are Unicode marks (Mn/Mc), so \w drops them.
Any [^\w...] strip or [^\W\d_]+ word split on Kannada, Telugu or Devanagari text therefore deletes matras or cuts words at them.
Rule here: a word character is a letter, a digit, an underscore or a combining mark (M*)."""
import re,unicodedata
def is_word_char(ch):
    return ch.isalnum() or ch=="_" or unicodedata.category(ch)[0]=="M"
def _mark_class():
    return "".join(re.escape(chr(i)) for i in range(0x0900,0x0E00) if unicodedata.category(chr(i))[0]=="M")
MARKS=_mark_class()
# letters (not digits, not underscore) plus Indic combining marks: whole native-script words stay in one piece
WORD=re.compile("(?:[^\\W\\d_]|[%s])+"%MARKS,re.U)
def strip_punct(t):
    """drop everything that is not a word character; keeps vowel signs and viramas"""
    return "".join(ch for ch in (t or "") if is_word_char(ch))
def norm_keep_marks(s):
    """lower-case, punctuation to space, whitespace collapsed; marks kept (the metric normaliser used by cer.py)"""
    s=(s or "").lower()
    return re.sub(r"\s+"," ","".join(ch if (is_word_char(ch) or ch.isspace()) else " " for ch in s)).strip()
