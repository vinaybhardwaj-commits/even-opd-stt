"""v0.4 unified mixed-script CTC output space (v0.4-local; the sttft-v3 tree is NOT modified).
Output classes per utterance = 1025:
  0..255  native pieces of the utterance's HOST language slice of the base 5633 head (language_masks.json), 256 = CTC blank (last entry of every slice)
  257..   Latin SentencePiece pieces (data/latin_spm.model, 768) from the NEW head_latin, id = 257 + spm_id
Routing of a target word: ASCII word (letters/digits/apostrophe, e.g. 'sugar', 'B12', '10', '4th') -> Latin head, for EVERY language incl. en and code-mixed rows
(the native vocabs have no digits, so numerals would otherwise become <unk>); any other word -> the host language's native tokenizer.
Host language: the row's lang if the base model has a slice for it; otherwise (en, or any language without a slice) the dominant native script of the row's
non-ASCII words, else 'hi'. Pure-English rows therefore train entirely on the Latin head + blank; the host slice only provides the blank and competing native classes.
decode_heldout.py uses the same convention (non kn/hi/te -> 'hi')."""
import re,json,glob,os,unicodedata,collections
import torch
BLANK=256; LAT_OFF=257; DEFAULT_HOST='hi'
LATIN=re.compile(r"^[A-Za-z0-9][A-Za-z0-9']*$")
SCRIPT_LANG={'DEVANAGARI':'hi','KANNADA':'kn','TELUGU':'te','TAMIL':'ta','MALAYALAM':'ml','BENGALI':'bn','GUJARATI':'gu','GURMUKHI':'pa','ORIYA':'or','ARABIC':'ur'}
def is_latin(w): return bool(LATIN.match(w))
def word_script(w):
    for c in w:
        if c.isalpha(): return unicodedata.name(c,'?').split()[0]
    return None
def host_lang(lang,text,langs):
    if lang in langs: return lang
    c=collections.Counter(SCRIPT_LANG.get(word_script(w)) for w in text.split() if not is_latin(w))
    c={k:v for k,v in c.items() if k in langs}
    return max(c,key=c.get) if c else DEFAULT_HOST
def encode(text,tok,sp):
    """text -> unified target ids. tok: native tokenizer of the host language (ids 0..255); sp: Latin SentencePiece."""
    out=[]; run=[]
    def fl():
        if run: out.extend(tok.encode(' '.join(run))); run.clear()
    for w in text.split():
        if is_latin(w): fl(); out.extend(LAT_OFF+i for i in sp.encode(w))
        else: run.append(w)
    fl(); return out
class NativeSlices:
    """per-language 257-wide slices (256 pieces + blank) of the base 5633 head"""
    def __init__(self,idx,device='cpu'):
        self.idx={k:torch.as_tensor(v,device=device) for k,v in idx.items()}; self.langs=set(self.idx)
        assert DEFAULT_HOST in self.langs
        for k,v in self.idx.items(): assert len(v)==257,(k,len(v))
    @classmethod
    def from_masks(cls,masks,device='cpu'):
        return cls({k:[i for i,b in enumerate(v) if b] for k,v in masks.items()},device)
    @classmethod
    def from_json(cls,path,device='cpu'): return cls.from_masks(json.load(open(path)),device)
    @classmethod
    def synthetic(cls,langs=('hi','kn','te','ta','ml'),V=5633,device='cpu'):
        g=torch.Generator().manual_seed(0); idx={}
        for l in langs: idx[l]=sorted(torch.randperm(V-1,generator=g)[:256].tolist())+[V-1]
        return cls(idx,device)
    def native_lp(self,logits,hosts):              # logits [B,T,5633] -> [B,T,257]
        bad=[h for h in hosts if h not in self.langs]; assert not bad,'no native slice for host %s (resolve with host_lang first)'%bad
        return torch.stack([logits[b][:,self.idx[h]].log_softmax(-1) for b,h in enumerate(hosts)])
def unified_logprobs(native_lp,latin_logits):     # -> [B,T,257+NL] log-probs; blank = 256
    return torch.cat([native_lp.float(),latin_logits.float()],-1).log_softmax(-1)
def local_masks_json():
    g=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*/assets/language_masks.json'))
    return g[0] if g else None
