"""ROUND D copy of train_v06.py. Round D changes: (1) LANGUAGE TOKEN per row (--lang_token 1: prefix sot,<|lang|>,transcribe,notimestamps; the language token is a predicted label so the model can detect language at decode); (2) EMPTY TARGETS allowed (text "" -> prefix + eos); (3) on-the-fly AUGMENTATION on train rows (--aug 1: synthetic RIR RT60 0.3-1.0 s, babble from synthetic-TTS rows / corridor noise at 0-10 dB SNR, light 8 kHz mu-law codec), never on dev; (4) /home/eta paths mapped to /vol/home (Modal); hints are not used in Round D. Original header: v0.6 (round C) copy of train_v05.py: + PROMPTED ROWS (--hints, --prompt_frac 0.5, --wrong_frac 0.1: <|startofprev|> + doctor hint list + 3 decoys, same format as decode_consults_v06.py, loss masked on the prompt), + EXT stream (--ext, --ext_frac, hard cap 0.15), synth_frac default 0.05. With --hints absent and ext_frac 0 the samples, loss and schedule are identical to train_v05.py (patch gate).
ORIGINAL v0.5 header: v0.5 Whisper continued fine-tune (HF large-v3, mixed script, no language token).  Derived from v0.4 train_whisper_m.py with these deliberate changes:
 1. MIX: a deterministic sample schedule mixes main / synth / pool at --synth_frac / --pool_frac of SAMPLES (default synth 0.15). Same seed => same schedule, so resume = slice (no audio decoded for consumed micro-batches).
 2. LABELS FIX (always on): v0.4 fed labels that began with <sot>, so HF's shift-right gave decoder input [sot,sot,transcribe,notimestamps,text] while decode uses [sot,transcribe,notimestamps]. Here decoder_input=ids[:-1], labels=ids[1:], first two label slots (transcribe, notimestamps) masked.
 3. CLINICAL-SPAN LOSS WEIGHT (--span_w, default 2.0): tokens overlapping a clinical term (row['terms'] list, else --lexicon file of Latin-script terms) get weight span_w; loss = sum(w*ce)/sum(w).
 4. Patient-clean dev (built by build_manifests.py). Timed atomic last/ checkpoint every CKPT_SEC (900 s), STOP file, TRAIN_DONE marker, resume with a 20-step LR re-warm (Adam moments are not saved: 12 GB).
usage: train_v05.py --work DIR --init MODEL_DIR --main M.jsonl [--synth S.jsonl] [--pool P.jsonl] --dev D.jsonl --steps N [--resume]"""
import os, sys, json, time, math, random, argparse, threading, unicodedata, re, shutil
import numpy as np, torch, soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizerFast
ap = argparse.ArgumentParser()
ap.add_argument('--work', required=True); ap.add_argument('--init', required=True); ap.add_argument('--main', required=True); ap.add_argument('--synth'); ap.add_argument('--pool'); ap.add_argument('--dev', required=True)
ap.add_argument('--steps', type=int, required=True); ap.add_argument('--synth_frac', type=float, default=0.05); ap.add_argument('--pool_frac', type=float, default=0.0)
ap.add_argument('--ext'); ap.add_argument('--ext_frac', type=float, default=0.0); ap.add_argument('--hints'); ap.add_argument('--prompt_frac', type=float, default=0.5); ap.add_argument('--wrong_frac', type=float, default=0.1); ap.add_argument('--prompt_tok', type=int, default=120)
ap.add_argument('--span_w', type=float, default=2.0); ap.add_argument('--lang_token', type=int, default=1); ap.add_argument('--aug', type=int, default=1); ap.add_argument('--aug_p', type=float, default=0.6); ap.add_argument('--freeze_encoder', type=int, default=0); ap.add_argument('--lexicon'); 
ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--warm', type=float, default=0.05); ap.add_argument('--floor', type=float, default=0.1)
ap.add_argument('--bs', type=int, default=4); ap.add_argument('--accum', type=int, default=8); ap.add_argument('--eval_every', type=int, default=300); ap.add_argument('--dev_n', type=int, default=600)
ap.add_argument('--resume', action='store_true'); ap.add_argument('--deadline_s', type=float, default=0); ap.add_argument('--seed', type=int, default=7); ap.add_argument('--workers', type=int, default=6)
a = ap.parse_args(); os.makedirs(a.work, exist_ok=True); LOG = a.work + '/train.log'
import torch.distributed as dist
RANK = int(os.environ.get('RANK', 0)); WS = int(os.environ.get('WORLD_SIZE', 1)); LR_ = int(os.environ.get('LOCAL_RANK', 0)); IS0 = RANK == 0
if WS > 1: torch.cuda.set_device(LR_); dist.init_process_group('nccl', timeout=__import__('datetime').timedelta(minutes=30))
assert (a.accum % WS) == 0, 'accum %d must be divisible by world size %d (global batch stays bs*accum samples)' % (a.accum, WS)
def log(s):
    if not IS0: return
    s = time.strftime('%H:%M:%S ') + s; print(s, flush=True); open(LOG, 'a').write(s + '\n')
def barrier():
    if WS > 1: dist.barrier()
def hb():
    while True: open(a.work + '/heartbeat', 'w').write(str(int(time.time()))); time.sleep(60)
if IS0: threading.Thread(target=hb, daemon=True).start()
def stopped(): return os.path.exists(a.work + '/STOP') or os.path.exists(os.path.dirname(os.path.abspath(a.work)) + '/STOP')
def norm(t):
    t = unicodedata.normalize('NFC', t); t = ''.join(' ' if unicodedata.category(c)[0] in 'PSC' and c != "'" else c for c in t); return re.sub(r'\s+', ' ', t).strip()
from rapidfuzz.distance import Levenshtein as Lv
def wer(refs, hyps): return sum(Lv.distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / max(1, sum(len(r.split()) for r in refs))
random.seed(a.seed); torch.manual_seed(a.seed + RANK); dev = ('cuda:%d' % LR_) if torch.cuda.is_available() else 'cpu'; dt = torch.float32; DT = 'cuda' if dev.startswith('cuda') else 'cpu'
P = WhisperProcessor.from_pretrained(a.init); P.tokenizer.set_prefix_tokens(language=None, task='transcribe', predict_timestamps=False)
FT = WhisperTokenizerFast.from_pretrained(a.init); PRE = P.tokenizer.prefix_tokens; EOS = P.tokenizer.eos_token_id
SOT, TRN, NOTS = FT.convert_tokens_to_ids(['<|startoftranscript|>', '<|transcribe|>', '<|notimestamps|>'])
LANGTOK = {L: FT.convert_tokens_to_ids('<|%s|>' % L) for L in ('en', 'hi', 'kn', 'te')}
def prefix(w):
    L = (w.get('lang') or '')[:2]
    return [SOT, LANGTOK[L], TRN, NOTS] if (a.lang_token and L in LANGTOK) else list(PRE)
def rows(p): return [json.loads(l) for l in open(p) if l.strip()] if p and os.path.exists(p) else []
MAIN, SYN, POOL, EXT, DEV = rows(a.main), rows(a.synth), rows(a.pool), rows(a.ext), rows(a.dev); random.Random(1).shuffle(DEV); DEV = DEV[:a.dev_n]
if not SYN: a.synth_frac = 0.0
if not POOL: a.pool_frac = 0.0
if not EXT: a.ext_frac = 0.0
a.ext_frac = min(a.ext_frac, 0.15)   # ROUNDC-PREP: external sets capped at 15% of samples
assert MAIN and DEV
LEX = []
if a.lexicon and os.path.exists(a.lexicon):
    t = open(a.lexicon).read(); LEX = json.loads(t) if t.lstrip().startswith('[') else [x.strip() for x in t.splitlines() if x.strip()]
    LEX = sorted({x.lower() for x in LEX if re.fullmatch(r"[A-Za-z0-9 \-']{3,}", x)}, key=len, reverse=True)
LEXRE = re.compile(r'(?<![A-Za-z0-9])(' + '|'.join(re.escape(x) for x in LEX) + r')(?![A-Za-z0-9])', re.I) if LEX else None
def spans(w):
    t = w['text']; out = []
    for term in w.get('terms') or []:
        for m in re.finditer(r'(?<![A-Za-z0-9])' + re.escape(term) + r'(?![A-Za-z0-9])', t, re.I): out.append(m.span())
    if not out and LEXRE: out = [m.span() for m in LEXRE.finditer(t)]
    return out
import zlib
HM = {}; SOP = FT.convert_tokens_to_ids('<|startofprev|>')
if a.hints and os.path.exists(a.hints):
    for l in open(a.hints):
        r = json.loads(l); HM[r['consult_uid']] = r
HK = sorted(HM)
_PC = {}
def prompt_ids(u):
    """[<|startofprev|>] + tokens(' ' + 'h1, h2, ..., d1, d2, d3') <= prompt_tok text tokens; hints de-duplicated in file (frequency) order and cut from the tail so the 3 decoys stay in (identical to decode_consults_v05_hints.py / v06)"""
    if u in _PC: return _PC[u]
    r = HM[u]; tk = lambda t: FT.encode(' ' + t, add_special_tokens=False); dec_ = [d for d in r.get('decoys', []) if d]; hs = []; seen = set()
    for h in r['hints']:
        if h not in seen: seen.add(h); hs.append(h)
    while hs and len(tk(', '.join(hs + dec_))) > a.prompt_tok: hs.pop()
    _PC[u] = [SOP] + tk(', '.join(hs + dec_))[:a.prompt_tok]; return _PC[u]
def pick_prompt(w):
    """deterministic per row id: (prompt token ids or None, kind) kind 'own'|'wrong'. Only main/pool rows whose consult has a hint list."""
    if not HM or w.get('src') in ('synth', 'ext') or w.get('uid') not in HM: return None, ''
    rg = random.Random(zlib.crc32(('%d|%s' % (a.seed, w.get('id'))).encode()))
    if rg.random() >= a.prompt_frac: return None, ''
    if rg.random() < a.wrong_frac:
        for _ in range(20):
            o = HK[rg.randrange(len(HK))]
            if HM[o].get('doctor_uid') != HM[w['uid']].get('doctor_uid'): return prompt_ids(o), 'wrong'
        return None, ''
    return prompt_ids(w['uid']), 'own'
def encode(w, allow_prompt=True):
    """ids = prefix + text + eos ; weights per TEXT+EOS token (1.0 or span_w)"""
    enc = FT(w['text'], add_special_tokens=False, return_offsets_mapping=True); ids = enc['input_ids'][:440]; off = enc['offset_mapping'][:440]
    Q = []; kind = ''
    if allow_prompt:
        Q, kind = pick_prompt(w); Q = Q or []
        if Q and len(enc['input_ids']) > 440 - len(Q): Q = []; kind = ''   # text too long to also fit the prompt in the 448-position decoder: unprompted
    sp = spans(w) if a.span_w != 1.0 else []
    wt = [a.span_w if any(o0 < e and o1 > s for s, e in sp) else 1.0 for o0, o1 in off] if sp else [1.0] * len(ids)
    pre = prefix(w); nctx = len(Q) + (1 if len(pre) == 4 else len(pre))   # with a language token only <|startoftranscript|> is context: the language token is learned
    wt = [1.0] * (len(pre) - (nctx - len(Q))) + wt if len(pre) == 4 else wt
    return Q + pre + ids + [EOS], wt + [1.0], bool(sp), nctx, kind
def vpath(p): return '/vol/home' + p[len('/home/eta'):] if p.startswith('/home/eta') and os.path.exists('/vol/home') else p
def read_part(p):
    """part = whole clip file, OR a slice [t0,t1] s of a longer file (consult flac): ref=='consult'/'slice', or (fallback) file longer than t1-t0+2 s"""
    with sf.SoundFile(vpath(p['path'])) as f:
        sr = f.samplerate; want = p.get('t1', 0) - p.get('t0', 0)
        if p.get('ref') in ('consult', 'slice') or (want > 0 and f.frames / sr > want + 2.0 and p.get('t0') is not None and p.get('ref') not in ('cut_wav', 'cut_flac')):
            f.seek(int(max(0, p['t0']) * sr)); x = f.read(int(want * sr) + 1, dtype='float32')
        else: x = f.read(dtype='float32')
    x = x if x.ndim == 1 else x.mean(1)
    if sr != 16000:
        import torchaudio; x = torchaudio.functional.resample(torch.from_numpy(x), sr, 16000).numpy()
    return x
def audio(w):
    out = []; prev = None
    for p in w['parts']:
        x = read_part(p)
        if prev is not None: out.append(np.zeros(int(min(2.0, max(0, p['t0'] - prev)) * 16000), dtype='float32'))
        out.append(x); prev = p['t1']
    return np.concatenate(out)[:480000]
SEEN = 0; FAILS = 0
import scipy.signal as _sig
def _rir(rng):
    rt60 = rng.uniform(0.3, 1.0); n = int(rt60 * 16000); t = np.arange(n) / 16000
    h = rng.standard_normal(n).astype('float32') * np.exp(-6.9078 * t / rt60).astype('float32'); h[:int(rng.uniform(0.0, 0.004) * 16000)] = 0; h[0] = 1.0
    return h / np.sqrt(np.sum(h ** 2))
def _babble(rng, n):
    if not SYN: return rng.standard_normal(n).astype('float32')
    out = np.zeros(n, 'float32')
    for _ in range(rng.integers(3, 7)):
        try:
            x = audio(SYN[rng.integers(len(SYN))])
            if len(x) < 1600: continue
            x = np.tile(x, int(np.ceil(n / len(x))))[:n]; out += x / (np.std(x) + 1e-6)
        except Exception: pass
    return out
def _corridor(rng, n):
    b = _sig.lfilter([1.0], [1.0, -0.98], rng.standard_normal(n)).astype('float32')   # brown-ish rumble
    bab = _babble(rng, n); bab = _sig.lfilter(*_sig.butter(4, 2500 / 8000, 'low'), bab).astype('float32')
    x = b / (np.std(b) + 1e-6) + 0.7 * bab / (np.std(bab) + 1e-6)
    for _ in range(rng.integers(0, 4)):   # door / footstep transients
        i = rng.integers(0, max(1, n - 800)); x[i:i + 800] += rng.standard_normal(800).astype('float32') * np.exp(-np.arange(800) / 120.0).astype('float32') * 4
    return x
def augment(x, w):
    rng = np.random.default_rng(zlib.crc32(('aug|%s|%d' % (w.get('id'), random.getrandbits(30))).encode()))
    if rng.random() >= a.aug_p or len(x) < 1600: return x
    empty = not w.get('text')
    if rng.random() < 0.4: x = _sig.fftconvolve(x, _rir(rng))[:len(x)].astype('float32')
    if rng.random() < 0.5:
        kind = 'corridor' if (empty or rng.random() < 0.4) else 'babble'   # intelligible babble never on empty targets
        nz = _corridor(rng, len(x)) if kind == 'corridor' else _babble(rng, len(x))
        snr = rng.uniform(0, 10); px = np.mean(x ** 2) + 1e-8; pn = np.mean(nz ** 2) + 1e-8
        x = x + nz * np.sqrt(px / (pn * 10 ** (snr / 10)))
    if rng.random() < 0.25:   # light codec: 8 kHz band-limit + mu-law 8 bit
        y = _sig.resample_poly(x, 1, 2); mu = 255.0; y = np.clip(y, -1, 1); q = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
        q = np.round(q * 127) / 127; y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu; x = _sig.resample_poly(y, 2, 1)[:len(x)].astype('float32')
    x = x * (10 ** (rng.uniform(-6, 6) / 20)); m = np.max(np.abs(x)) + 1e-8
    return (x / m * 0.99 if m > 1 else x).astype('float32')
class DS(torch.utils.data.Dataset):
    """a read error is logged WITH the path to stderr and the next row of the same dataset is taken; the trainer aborts only when failures exceed 1% of samples seen (per worker) (min 50 samples). Counters are per worker process and reported via the batch."""
    def __init__(s, R, prompts=True): s.R = R; s.fails = 0; s.seen = 0; s.prompts = prompts
    def __len__(s): return len(s.R)
    def __getitem__(s, i):
        for k in range(8):
            w = s.R[(i + k * 7919) % len(s.R)]; s.seen += 1
            try:
                ids, wt, hs, npre, kind = encode(w, s.prompts); x = audio(w)
                if s.prompts and a.aug: x = augment(x, w)   # s.prompts is True only for the training stream
                return P.feature_extractor(x, sampling_rate=16000, return_tensors='np').input_features[0], ids, wt, w['text'], hs, 0, npre, kind
            except Exception as e:
                s.fails += 1; print('READ_ERROR id=%s paths=%s err=%s: %s' % (w.get('id'), [p.get('path') for p in w.get('parts', [])], type(e).__name__, str(e) or repr(e)), file=sys.stderr, flush=True)
                if s.seen >= 50 and s.fails / s.seen > 0.01: raise RuntimeError('read failures %d of %d samples (>1%%); last path %s' % (s.fails, s.seen, [p.get('path') for p in w.get('parts', [])]))
                i = i  # try a substitute row
        raise RuntimeError('8 consecutive read errors near id=%s' % s.R[i % len(s.R)].get('id'))
def coll(b):
    f = torch.tensor(np.stack([x[0] for x in b])); L = max(len(x[1]) for x in b); ids = torch.full((len(b), L), EOS, dtype=torch.long); y = torch.full((len(b), L), -100, dtype=torch.long); W = torch.zeros(len(b), L)
    for i, x in enumerate(b):
        n = len(x[1]); ids[i, :n] = torch.tensor(x[1]); y[i, :n] = torch.tensor(x[1]); y[i, :x[6]] = -100; W[i, x[6]:n] = torch.tensor(x[2])   # loss masked on [prompt + prefix]; weights only on text+eos
    return f, ids, y, W, [x[3] for x in b], sum(x[4] for x in b), sum(x[7] == 'own' for x in b), sum(x[7] == 'wrong' for x in b)
def schedule(total_micro):
    """deterministic list of rows: each slot is synth with prob synth_frac, pool with pool_frac, else main; every stream cycles through its own seeded shuffles"""
    rng = random.Random(a.seed * 1000 + 5); streams = {}
    def nxt(name, R):
        st = streams.setdefault(name, [0, [], random.Random({'main': 11, 'synth': 22, 'pool': 33, 'ext': 44}[name] + a.seed)])
        if st[0] >= len(st[1]): st[1] = list(range(len(R))); st[2].shuffle(st[1]); st[0] = 0
        st[0] += 1; return R[st[1][st[0] - 1]]
    out = []
    for _ in range(total_micro):
        u = rng.random(); out.append(nxt('synth', SYN) if u < a.synth_frac else nxt('pool', POOL) if u < a.synth_frac + a.pool_frac else nxt('ext', EXT) if u < a.synth_frac + a.pool_frac + a.ext_frac else nxt('main', MAIN))
    return out
mb = a.bs * a.accum; total = a.steps; WARM = max(1, round(a.warm * total)); SCH = schedule(total * mb); ACC = a.accum // WS   # per-rank accumulation; global micro-batch j = SCH[j*bs:(j+1)*bs], rank r takes j % WS == r
log('world %d | main %d synth %d pool %d ext %d dev %d | steps %d (x%d samples) synth_frac %.2f pool_frac %.2f ext_frac %.2f span_w %.1f lexicon %d | hints %d prompt_frac %.2f wrong_frac %.2f | sched synth %d ext %d' % (
    WS, len(MAIN), len(SYN), len(POOL), len(EXT), len(DEV), total, mb, a.synth_frac, a.pool_frac, a.ext_frac, a.span_w, len(LEX), len(HM), a.prompt_frac if HM else 0.0, a.wrong_frac, sum(r.get('src') == 'synth' for r in SCH), sum(r.get('src') == 'ext' for r in SCH)))
def load_model(path):
    m = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=dt).to(dev); m.config.forced_decoder_ids = None; m.generation_config.forced_decoder_ids = None
    if DT == 'cuda': m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); m.config.use_cache = False
    return m
def wrap(m): return torch.nn.parallel.DistributedDataParallel(m, device_ids=[LR_]) if WS > 1 else m
step = 0; best = 9.0; REWARM = 0; step0 = 0; skip = 0; T_START = time.time()
def lr_at(s):
    base = a.lr * (s + 1) / WARM if s < WARM else a.lr * (a.floor + (1 - a.floor) * 0.5 * (1 + math.cos(math.pi * min(1, (s - WARM) / max(1, total - WARM)))))
    return base * min(1.0, (s - step0 + 1) / 50) if REWARM else base
def save(d, extra=None): M.save_pretrained(a.work + '/' + d); P.save_pretrained(a.work + '/' + d); json.dump(extra or {}, open(a.work + '/%s/state.json' % d, 'w'))
def save_last_atomic(extra):   # VERDICT F8: never a moment without a complete checkpoint (last -> last_old, tmp -> last, then drop old). rank 0 writes, all ranks wait.
    if IS0:
        shutil.rmtree(a.work + '/last_tmp', ignore_errors=True); save('last_tmp', extra); shutil.rmtree(a.work + '/last_old', ignore_errors=True)
        if os.path.exists(a.work + '/last'): os.rename(a.work + '/last', a.work + '/last_old')
        os.rename(a.work + '/last_tmp', a.work + '/last'); shutil.rmtree(a.work + '/last_old', ignore_errors=True)
    barrier()
def find_last():
    for d in ('last', 'last_old', 'last_tmp'):
        if os.path.exists('%s/%s/state.json' % (a.work, d)): return d
@torch.no_grad()
def evaluate():
    """dev decode sharded over ranks (DEV[r::WS]); hyps gathered; WER computed on rank 0 and broadcast"""
    M.eval(); H = []; Rf = []; M.config.use_cache = True; mine = DEV[RANK::WS]
    for f, ids, y, W, t, _, _o, _w in torch.utils.data.DataLoader(DS(mine, prompts=False), batch_size=16, collate_fn=coll, num_workers=min(a.workers, 4)):   # dev decode stays UNPROMPTED (comparable to v05)
        di = ids[:, :4].to(dev) if a.lang_token else torch.tensor([PRE] * len(t), device=dev)   # dev: decode with the row's language prefix
        with torch.autocast(DT, dtype=torch.bfloat16, enabled=(DT == 'cuda')): g = M.generate(input_features=f.to(dev, dt), decoder_input_ids=di, max_new_tokens=200, num_beams=1, do_sample=False)
        H += [norm(h) for h in P.tokenizer.batch_decode(g, skip_special_tokens=True)]; Rf += t
    M.train(); M.config.use_cache = (DT != 'cuda')
    if WS > 1:
        G = [None] * WS; dist.all_gather_object(G, (Rf, H)); Rf = [x for g in G for x in g[0]]; H = [x for g in G for x in g[1]]
    return wer(Rf, H)
M = load_model(a.init); LD = find_last()
if a.resume and LD:
    st = json.load(open(a.work + '/%s/state.json' % LD)); step = step0 = st['step']; best = st['best']; skip = st['micro']; REWARM = 1; del M; torch.cuda.empty_cache() if DT == 'cuda' else None
    M = load_model(a.work + '/' + LD); log('RESUMED from %s step %d micro %d best %.4f (50-step LR re-warm; world %d)' % (LD, step, skip, best, WS))
else:
    b0 = evaluate(); log('BASE dev WER %.4f (init %s)' % (b0, a.init))
if a.freeze_encoder:   # D-c student: encoder transferred from the Round D teacher and frozen; only the 4-layer turbo decoder trains
    for q in M.model.encoder.parameters(): q.requires_grad_(False)
    log('encoder frozen: %d trainable params' % sum(q.numel() for q in M.parameters() if q.requires_grad))
opt = torch.optim.AdamW([q for q in M.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.01); DM = wrap(M)
CKPT_SEC = float(os.environ.get('CKPT_SEC', '900')); LASTSAVE = time.time(); M.train(); t0 = time.time(); LS = []; opt.zero_grad(set_to_none=True); nspan = 0; nseen = 0; nown = 0; nwrong = 0
def flag(x):   # rank-0 decision broadcast to all ranks
    if WS == 1: return bool(x)
    t = torch.tensor([1 if x else 0], device=dev); dist.broadcast(t, 0); return bool(t.item())
G0 = skip   # global micro index (counted in global micro-batches of bs samples); step = G0 // a.accum
my = []     # this rank's samples: global micro j in [skip, total*accum) with j % WS == RANK
for j in range(skip, total * a.accum):
    if j % WS == RANK: my += SCH[j * a.bs:(j + 1) * a.bs]
i_in = 0
if skip < total * a.accum:
    for f, ids, y, W, _, hs, po, pw in torch.utils.data.DataLoader(DS(my), batch_size=a.bs, collate_fn=coll, num_workers=a.workers):
        ids, y, W = ids.to(dev), y.to(dev), W.to(dev)
        di, lab, wt = ids[:, :-1], y[:, 1:].clone(), W[:, 1:]   # Round D: context masking already in y (coll masks the first npre positions)   # v0.5 label fix: context [sot,transcribe,notimestamps,text]; predict text+eos only
        i_in += 1; last_micro = (i_in % ACC == 0)
        with (DM.no_sync() if (WS > 1 and not last_micro) else __import__('contextlib').nullcontext()):
            with torch.autocast(DT, dtype=torch.bfloat16, enabled=(DT == 'cuda')): lg = DM(input_features=f.to(dev, dt), decoder_input_ids=di).logits
            ce = torch.nn.functional.cross_entropy(lg.float().transpose(1, 2), lab, ignore_index=-100, reduction='none')
            m = (lab != -100).float(); loss = (ce * wt * m).sum() / (wt * m).sum().clamp(min=1); nspan += hs; nseen += len(f); nown += po; nwrong += pw
            (loss / ACC).backward(); LS.append(loss.item())
        if last_micro:
            for g in opt.param_groups: g['lr'] = lr_at(step)
            gn = torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1; micro_g = step * a.accum
            stop = flag(IS0 and stopped())
            if stop: log('STOP file: finishing')
            ev = step % a.eval_every == 0 or step >= total or stop
            if step % 10 == 0 or step <= 3: log('step %d/%d loss %.4f gn %.2f lr %.2e span-rows %d/%d prompted own %d wrong %d %.0fs' % (step, total, np.mean(LS[-ACC * 10:]), gn, lr_at(step), nspan, nseen, nown, nwrong, time.time() - t0))
            if flag(IS0 and time.time() - LASTSAVE > CKPT_SEC) and not ev: save_last_atomic({'step': step, 'best': best, 'micro': micro_g}); LASTSAVE = time.time(); log('TIMED last/ saved at step %d' % step)
            if ev:
                w = evaluate(); log('EVAL step %d dev WER %.4f (best %.4f)' % (step, w, best))
                if w < best:
                    best = w
                    if IS0: save('best', {'step': step, 'wer': w})
                    barrier(); log('NEW BEST')
                save_last_atomic({'step': step, 'best': best, 'micro': micro_g}); LASTSAVE = time.time()
            elif flag(IS0 and a.deadline_s and time.time() - T_START > a.deadline_s):
                save_last_atomic({'step': step, 'best': best, 'micro': micro_g}); log('DEADLINE: saved last/ at step %d, exiting for the next chained run' % step); barrier(); sys.exit(0)
            if step >= total or stop: break
if IS0: save('final', {'step': step, 'best': best}); open(a.work + '/TRAIN_DONE', 'w').write(json.dumps({'step': step, 'best_wer': best}))
barrier(); log('TRAIN_DONE step %d best WER %.4f' % (step, best))
