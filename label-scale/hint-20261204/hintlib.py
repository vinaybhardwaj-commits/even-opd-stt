"""Decode-time hint biasing for IndicConformer CTC: hint-word -> native-script variants -> vocab-token trie -> CTC prefix beam search with per-token boosting (context-biasing / boosting tree, same idea as NeMo GPU-PB / pyctcdecode hotwords, implemented here because the model ships as ONNX, not NeMo).
Pure python + numpy + indic_transliteration (no torch)."""
import sys; sys.dont_write_bytecode = True
import re, itertools, json, math, glob, os
import numpy as np
from indic_transliteration import sanscript

SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*"))[0]
def load_vocab():
    return json.load(open(SNAP + "/assets/vocab.json"))
SCRIPT = {"hi": sanscript.DEVANAGARI, "kn": sanscript.KANNADA, "te": sanscript.TELUGU, "ml": sanscript.MALAYALAM, "mr": sanscript.DEVANAGARI}
BLANK = 256

# ---- Latin brand/generic spelling -> candidate ITRANS spellings (English-accented Indic pronunciation), most plausible first
_CONS = {"b": ["b"], "c": ["k", "s", "ch"], "d": ["D", "d"], "f": ["ph", "f"], "g": ["g", "j"], "h": ["h"], "j": ["j"], "k": ["k"], "l": ["l"], "m": ["m"], "n": ["n"],
         "p": ["p"], "q": ["k"], "r": ["r"], "s": ["s", "sh"], "t": ["T", "t"], "v": ["v"], "w": ["v"], "x": ["ks"], "z": ["j", "z"]}
_VOW = {"a": ["a", "e", "A"], "e": ["e", "i", "a"], "i": ["i", "ai", "I"], "o": ["o", "a"], "u": ["u", "a", "U"], "y": ["i", "ai", "y"]}
_DIG = {"ch": ["ch"], "sh": ["sh"], "th": ["th", "T", "t"], "ph": ["ph", "f"], "ck": ["k"], "kh": ["kh"], "gh": ["g", "gh"], "dh": ["D", "d", "dh"], "oo": ["U", "u"], "ee": ["I", "i"], "aa": ["A"],
        "ai": ["ai", "e"], "ay": ["e", "ai"], "oa": ["o"], "ea": ["I", "i", "e"], "au": ["o", "au"], "ou": ["au", "u"], "ie": ["I", "i"], "ll": ["l"], "tt": ["T", "t"], "ss": ["s"], "pp": ["p"], "nn": ["n"], "mm": ["m"], "cc": ["k"], "dd": ["D", "d"], "gg": ["g"], "ff": ["ph"], "rr": ["r"], "bb": ["b"], "tion": ["shan", "shana"]}
def _units(w):
    w = w.lower(); out = []; i = 0
    while i < len(w):
        for L in (4, 2):
            seg = w[i:i + L]
            if len(seg) == L and seg in _DIG: out.append(_DIG[seg]); i += L; break
        else:
            ch = w[i]
            if ch in _CONS: out.append(_CONS[ch])
            elif ch in _VOW: out.append(_VOW[ch])
            i += 1
    return out
def itrans_variants(word, max_n=200):
    us = _units(word)
    if not us or len(us) > 14: return []
    combos = sorted(itertools.islice(itertools.product(*[list(enumerate(u)) for u in us]), 20000), key=lambda c: sum(i for i, _ in c))
    outs = []
    for c in combos:
        s = "".join(x for _, x in c)
        outs.append(s)
        if not re.search(r"[aeiouAEIOU]$|ai$", s): outs.append(s + "a")      # consonant-final: explicit schwa spelling too
        if len(outs) >= max_n: break
    seen = []; [seen.append(o) for o in outs if o not in seen]
    return seen
def native_variants(word, lang, match, max_keep=24):
    """native-script spellings of `word`; kept only if the study scorer's own matcher (tmatch on comparison forms) would count them as the word. `match(native, word)->bool`."""
    sc = SCRIPT.get(lang, sanscript.DEVANAGARI); out = []
    for v in itrans_variants(word):
        try: n = sanscript.transliterate(v, sanscript.ITRANS, sc)
        except Exception: continue
        if n and n not in out and match(n, word): out.append(n)
        if len(out) >= max_keep: break
    return out

# ---- tokenisation into the model's 256-piece vocabulary
def tokenize_variants(native, pieces):
    """returns list of token-id sequences: minimal-piece segmentation and finest (char-level) segmentation, first piece must carry the word-start marker."""
    idx = {p: i for i, p in enumerate(pieces) if i != BLANK and p not in ("<unk>", "|")}
    s = "▁" + native; n = len(s); res = []
    for mode in ("min", "fine"):
        INF = 10 ** 9; best = [INF] * (n + 1); back = [None] * (n + 1); best[0] = 0
        for i in range(n):
            if best[i] >= INF: continue
            for j in range(i + 1, min(n, i + 8) + 1):
                p = s[i:j]
                if p in idx:
                    L = j - i
                    cost = 1.0 if mode == "min" else (1.0 if L <= 2 else 3.0 * L)    # min: fewest pieces; fine: avoid long pieces (word-start marker + 1 char = 2 chars)
                    if best[i] + cost < best[j]: best[j] = best[i] + cost; back[j] = i
        if best[n] >= INF: continue
        seq = []; j = n
        while j > 0: i = back[j]; seq.append(idx[s[i:j]]); j = i
        seq = tuple(reversed(seq))
        if seq not in res: res.append(seq)
    return res

# ---- boosting trie
class Trie:
    def __init__(self): self.ch = [{}]; self.term = [False]; self.depth = [0]
    def add(self, seq):
        n = 0
        for t in seq:
            if t not in self.ch[n]:
                self.ch.append({}); self.term.append(False); self.depth.append(self.depth[n] + 1); self.ch[n][t] = len(self.ch) - 1
            n = self.ch[n][t]
        self.term[n] = True
    def step(self, node, pend, tok):
        """-> (node, pend, delta_tokens_credited) ; delta may be negative (partial credit withdrawn). Credit unit = 1 token."""
        d = 0
        nxt = self.ch[node].get(tok)
        if nxt is None:
            d -= pend; node = 0; pend = 0
            nxt = self.ch[0].get(tok)
            if nxt is None: return 0, 0, d
        d += 1; pend = 0 if self.term[nxt] else pend + 1
        return nxt, pend, d

def lse(a, b):
    if a == -math.inf: return b
    if b == -math.inf: return a
    m = max(a, b); return m + math.log(math.exp(a - m) + math.exp(b - m))

def ctc_beam(lp, trie=None, boost=0.0, beam=10, thr=-12.0):
    """lp: (T, V) log-probs with blank = V-1. Prefix beam search; with a trie, every token that advances a hint path earns `boost` nats, withdrawn if the path breaks before a word end. Returns token-id list."""
    T, V = lp.shape; blank = V - 1; NEG = -math.inf
    beams = {(): [0.0, NEG, 0, 0, 0.0]}      # prefix -> [pb, pnb, node, pend, bonus]
    use = trie is not None and boost != 0.0
    for t in range(T):
        row = lp[t].astype(np.float64)
        cand = [int(c) for c in np.nonzero(row > thr)[0] if c != blank]
        lb = row[blank]; nb = {}
        for pre, (pb, pnb, node, pend, bon) in beams.items():
            ptot = lse(pb, pnb)
            e = nb.setdefault(pre, [NEG, NEG, node, pend, bon]); e[0] = lse(e[0], ptot + lb)
            last = pre[-1] if pre else None
            if last is not None and last != blank: e[1] = lse(e[1], pnb + row[last])
            for c in cand:
                np_ = pre + (c,)
                if c == last: add = pb + row[c]
                else: add = ptot + row[c]
                if add == NEG: continue
                if np_ in nb: x = nb[np_]
                else:
                    if use:
                        n2, p2, d = trie.step(node, pend, c); x = [NEG, NEG, n2, p2, bon + boost * d]
                    else: x = [NEG, NEG, 0, 0, 0.0]
                    nb[np_] = x
                x[1] = lse(x[1], add)
        if len(nb) > beam:
            keep = sorted(nb.items(), key=lambda kv: -(lse(kv[1][0], kv[1][1]) + kv[1][4]))[:beam]; nb = dict(keep)
        beams = nb
    best = max(beams.items(), key=lambda kv: lse(kv[1][0], kv[1][1]) + kv[1][4] - boost * kv[1][3])[0]
    return list(best)

def greedy(lp):
    blank = lp.shape[1] - 1; idx = lp.argmax(1); out = []; prev = -1
    for i in idx:
        if i != prev and i != blank: out.append(int(i))
        prev = i
    return out
def ids_to_text(ids, pieces):
    return "".join(pieces[i] for i in ids).replace("▁", " ").strip()

def build_trie(hint_tokens, lang, pieces, match):
    """hint_tokens: Latin tokens. Returns (trie, n_variants_total, per_token_variant_counts)."""
    tr = Trie(); cnt = {}; total = 0
    for h in hint_tokens:
        k = 0
        for nat in native_variants(h, lang, match):
            for seq in tokenize_variants(nat, pieces): tr.add(seq); k += 1
        cnt[h] = k; total += k
    return tr, total, cnt
