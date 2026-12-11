"""Round D number / dose post-processor (week-1 shadow decoder and Round D target normalisation).

Target style is Koyal's (Adalat AI): ASCII digits, a space between number and unit, decimal points kept,
`0.5 mg`, `500 mg`, `5 दिन`, `2 बार`. Rules are deliberately conservative: Indic number words are only turned
into digits when they are clearly numeric (followed by a unit / dose / duration word, or a multi-word number),
because words like `ಒಂದು` / `एक` / `ఒక` / `one` are also articles in running speech.

normalize(text) -> text. Pure function, no I/O, safe to run on every window and on training targets.
"""
import re, unicodedata

NATIVE_DIG = str.maketrans("०१२३४५६७८९೦೧೨೩೪೫೬೭೮೯౦౧౨౩౪౫౬౭౮౯", "0123456789" * 3)

# ---- number words: value tables (single tokens). 100/1000 are multipliers. -----------------
EN = {"zero": 0, "oh": None, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
      "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
      "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
      "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000}
EN.pop("oh")
HI = {"शून्य": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "छह": 6, "छः": 6, "छे": 6, "सात": 7, "आठ": 8,
      "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "पन्द्रह": 15, "सोलह": 16, "सत्रह": 17,
      "अठारह": 18, "उन्नीस": 19, "बीस": 20, "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पैंतालीस": 45, "पचास": 50, "साठ": 60,
      "सत्तर": 70, "पचहत्तर": 75, "अस्सी": 80, "नब्बे": 90, "सौ": 100, "हज़ार": 1000, "हजार": 1000}
KN = {"ಸೊನ್ನೆ": 0, "ಒಂದು": 1, "ಎರಡು": 2, "ಮೂರು": 3, "ನಾಲ್ಕು": 4, "ಐದು": 5, "ಆರು": 6, "ಏಳು": 7, "ಎಂಟು": 8, "ಒಂಬತ್ತು": 9,
      "ಹತ್ತು": 10, "ಹನ್ನೊಂದು": 11, "ಹನ್ನೆರಡು": 12, "ಹದಿನೈದು": 15, "ಇಪ್ಪತ್ತು": 20, "ಇಪ್ಪತ್ತೈದು": 25, "ಮೂವತ್ತು": 30,
      "ನಲವತ್ತು": 40, "ಐವತ್ತು": 50, "ಅರವತ್ತು": 60, "ಎಪ್ಪತ್ತು": 70, "ಎಪ್ಪತ್ತೈದು": 75, "ಎಂಬತ್ತು": 80, "ತೊಂಬತ್ತು": 90,
      "ನೂರು": 100, "ನೂರ": 100, "ಇನ್ನೂರು": 200, "ಮುನ್ನೂರು": 300, "ನಾನೂರು": 400, "ಐನೂರು": 500, "ಸಾವಿರ": 1000}
TE = {"సున్నా": 0, "ఒకటి": 1, "రెండు": 2, "మూడు": 3, "నాలుగు": 4, "ఐదు": 5, "ఆరు": 6, "ఏడు": 7, "ఎనిమిది": 8, "తొమ్మిది": 9,
      "పది": 10, "పదిహేను": 15, "ఇరవై": 20, "ముప్పై": 30, "నలభై": 40, "యాభై": 50, "అరవై": 60, "డెబ్బై": 70, "ఎనభై": 80,
      "తొంభై": 90, "వంద": 100, "వందల": 100, "వందలు": 100, "వెయ్యి": 1000}
NUMW = {**EN, **HI, **KN, **TE}
POINT = {"point", "दशमलव", "पॉइंट", "प्वाइंट", "ದಶಮಾಂಶ", "ಪಾಯಿಂಟ್", "పాయింట్", "దశాంశ"}

# ---- context words that make a preceding number "clearly numeric" ----------------------------
UNIT_CANON = {"mg": "mg", "mgs": "mg", "milligram": "mg", "milligrams": "mg", "milligramme": "mg", "mcg": "mcg", "µg": "mcg",
              "microgram": "mcg", "micrograms": "mcg", "ml": "ml", "mls": "ml", "millilitre": "ml", "milliliter": "ml",
              "millilitres": "ml", "milliliters": "ml", "g": "g", "gm": "g", "gms": "g", "gram": "g", "grams": "g", "kg": "kg",
              "iu": "IU", "units": "units", "unit": "unit"}
CTX = set(UNIT_CANON) | {
    "tablet", "tablets", "tab", "tabs", "capsule", "capsules", "cap", "caps", "days", "day", "weeks", "week", "months", "month",
    "times", "time", "hours", "hour", "years", "year", "drops", "puffs", "units", "%", "percent", "minutes", "doses", "dose",
    "मिलीग्राम", "मिग्रा", "दिन", "हफ्ते", "हफ़्ते", "हफ्ता", "महीने", "महीना", "बार", "गोली", "गोलियां", "टैबलेट", "घंटे", "साल",
    "ಮಿಲಿಗ್ರಾಂ", "ದಿನ", "ದಿನಾ", "ದಿನಗಳು", "ದಿವಸ", "ವಾರ", "ತಿಂಗಳು", "ಸಲ", "ಸರಿ", "ಮಾತ್ರೆ", "ಮಾತ್ರೆಗಳು", "ಟ್ಯಾಬ್ಲೆಟ್", "ಗಂಟೆ", "ವರ್ಷ",
    "మిల్లీగ్రాము", "రోజులు", "రోజు", "వారాలు", "వారం", "నెలలు", "నెల", "సార్లు", "మాత్ర", "మాత్రలు", "టాబ్లెట్", "గంటలు", "సంవత్సరాలు"}
TRAIL = ".,;:!?)\"'।"
LEAD = "(\"'"

def _strip(tok):
    a = 0; b = len(tok)
    while a < b and tok[a] in LEAD: a += 1
    while b > a and tok[b - 1] in TRAIL: b -= 1
    return tok[:a], tok[a:b], tok[b:]

def _val(core):
    w = core.lower()
    if w in NUMW: return NUMW[w]
    if re.fullmatch(r"\d+", w): return int(w)
    return None

def _parse(vals):
    """additive/multiplicative parse of a run of number values; returns int or None if the run isn't one number."""
    total, cur, last = 0, 0, None
    for v in vals:
        if v in (100, 1000):
            if v == 100: cur = (cur or 1) * 100
            else: total += (cur or 1) * 1000; cur = 0
        else:
            if last is not None and last not in (100, 1000):
                # "twenty five" ok (tens then unit digit); anything else isn't one number
                if not (last % 10 == 0 and 20 <= last <= 90 and 1 <= v <= 9): return None
            elif last in (100, 1000) and v >= 100: return None
            cur += v
        last = v
    return total + cur

def _is_ctx(core):
    c = core.lower()
    return c in CTX or bool(re.fullmatch(r"(mg|mcg|ml|g|gm|kg)", c))

def _words_to_digits(text):
    toks = text.split(" ")
    out, i = [], 0
    while i < len(toks):
        pre, core, post = _strip(toks[i])
        v = _val(core) if core else None
        is_word = core.lower() in NUMW or core.lower() in POINT if core else False
        if v is None or not (core.lower() in NUMW):
            out.append(toks[i]); i += 1; continue
        # collect a run of number words / digits / point (no punctuation inside the run except at its end)
        j, vals, words, point_at, end_post = i, [], [], None, ""
        while j < len(toks):
            p2, c2, q2 = _strip(toks[j])
            if p2 and j > i: break
            lc = c2.lower()
            if lc in POINT and point_at is None and vals: point_at = len(vals); words.append(c2); j += 1
            elif lc in NUMW or (re.fullmatch(r"\d", lc) and point_at is not None):
                vals.append(NUMW.get(lc, int(lc) if lc.isdigit() else None)); words.append(c2); j += 1
            else: break
            if q2: end_post = q2; break
        nxt = _strip(toks[j])[1] if j < len(toks) and not end_post else ""
        ctx = _is_ctx(nxt) if nxt else False
        val = None
        if point_at is not None and point_at < len(vals):
            ip = _parse(vals[:point_at]); dec = vals[point_at:]
            if ip is not None and all(d is not None and 0 <= d <= 9 for d in dec): val = "%d.%s" % (ip, "".join(str(d) for d in dec))
        elif point_at is None:
            p = _parse(vals)
            if p is None and len(vals) == 2 and 1 <= vals[0] <= 9 and 10 <= vals[1] <= 99 and ctx: p = vals[0] * 100 + vals[1]   # "six fifty mg"
            # a schedule like "one zero one" / "ఒకటి సున్నా ఒకటి"
            if p is None and len(vals) == 3 and all(x in (0, 1, 2) for x in vals): val = "%d-%d-%d" % tuple(vals)
            elif p is not None and (ctx or len(vals) >= 2): val = str(p)
        if val is None:
            out.append(toks[i]); i += 1; continue
        if point_at is not None and point_at >= len(vals): j -= 1   # dangling "point"
        out.append(pre + val + end_post); i = j + (1 if end_post else 0)
    return " ".join(out)

_UNIT_RX = r"(milligrams?|milligramme|mgs?|micrograms?|mcg|µg|millilit(?:re|er)s?|mls?|gms?|grams?|g|kg|iu)"

def normalize(text):
    if not text: return text
    t = unicodedata.normalize("NFC", text).translate(NATIVE_DIG)
    t = re.sub(r"\s+", " ", t).strip()
    t = _words_to_digits(t)
    # "two or 3 weeks" / "दो या 3 दिन" -> both numbers as digits (range before a converted number)
    def rng(m):
        v = NUMW.get(m.group(1).lower()); return (str(v) if v is not None else m.group(1)) + " " + m.group(2) + " " + m.group(3)
    t = re.sub(r"(?<!\S)(\S+) (or|to|या|से|ಅಥವಾ|ರಿಂದ|లేదా|నుంచి) (\d+)(?=\s)", lambda m: rng(m) if m.group(1).lower() in NUMW and NUMW[m.group(1).lower()] < 100 else m.group(0), t)
    # lost decimal point: "0 5mg" / "0 5 mg" / "0, 5 mg" -> "0.5 mg"; "2 5mg" -> "2.5 mg"
    t = re.sub(r"(?<![\d.])0[ ,]\s*(\d{1,3})\s*(?=" + _UNIT_RX + r"\b)", r"0.\1 ", t, flags=re.I)
    t = re.sub(r"(?<![\d.])([1-9])\s+(5)\s*(?=(mg|mcg|ml)\b)", r"\1.\2 ", t, flags=re.I)
    t = re.sub(r"(?<![\d.])(\d+)\s+(?:point|dot)\s+(\d+)\b", r"\1.\2", t, flags=re.I)
    # number + unit: one space, canonical lower-case unit
    def unit(m): return m.group(1) + " " + UNIT_CANON.get(m.group(2).lower(), m.group(2).lower())
    t = re.sub(r"(\d)\s*" + _UNIT_RX + r"(?![\w])", unit, t, flags=re.I)
    # spaced schedules "1 0 1" -> "1-0-1"; "101" right after a dose -> "1-0-1"
    t = re.sub(r"(?<![\d.\-])([012])[ \-]([012])[ \-]([012])(?![\d.\-])", r"\1-\2-\3", t)
    t = re.sub(r"(\d+(?:\.\d+)? (?:mg|mcg|ml|g)) ([01])([01])([01])\b", r"\1 \2-\3-\4", t)
    return re.sub(r"\s+", " ", t).strip()

if __name__ == "__main__":
    import sys
    for line in sys.stdin: print(normalize(line.rstrip("\n")))
