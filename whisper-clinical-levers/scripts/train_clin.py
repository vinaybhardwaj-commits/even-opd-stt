#!/usr/bin/env python3
"""LEVER B (clinical-weighted): continues from the v0.1 fine-tune. Windows with labelled clinical terms are oversampled (--os x) and target tokens inside clinical-term spans get loss weight --w_clin (default 3).
Base recipe, quoted from train.py: full fine-tune of openai/whisper-large-v3-turbo on consult English (Saaras v4 teacher text, clinical words corrected).
fp32 master weights + bf16 autocast, AdamW lr 1e-5, 10% warmup then linear decay, 3 epochs. Evaluates every 10% of the steps on
(a) dev WER (patient-disjoint), (b) clinical-term dev recall, (c) forgetting guard: LibriSpeech test-clean subset WER must stay <= 1.10x base.
Keeps best (lowest dev WER among guard-eligible evals) and final. --smoke N overfits N windows for a few steps and checks the loss."""
import os, sys, json, random, time, math, argparse, re, collections
sys.dont_write_bytecode = True
import numpy as np, torch, soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
import jiwer
from rapidfuzz import fuzz
from transformers import WhisperTokenizerFast
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinw import term_list, span_weights

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="work/init_best_fp16"); ap.add_argument("--w_clin", type=float, default=3.0); ap.add_argument("--os", type=int, default=3)
ap.add_argument("--heldout600", default="data/heldout600.tsv")
ap.add_argument("--train", default="data/train_final.jsonl"); ap.add_argument("--dev", default="data/dev_final.jsonl")
ap.add_argument("--audio", default="data/audio"); ap.add_argument("--out", default="work/run")
ap.add_argument("--ls", default="data/ls_clean")
ap.add_argument("--epochs", type=float, default=1); ap.add_argument("--lr", type=float, default=5e-6)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--warmup", type=float, default=0.1); ap.add_argument("--evals", type=int, default=5)
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--dev_limit", type=int, default=0); ap.add_argument("--p_ts", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=20261206); ap.add_argument("--guard", type=float, default=1.10)
ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--heldout_uids", default="data/heldout_uids.txt"); ap.add_argument("--heldout_patients", default="data/heldout_patients.txt")
A = ap.parse_args()
random.seed(A.seed); np.random.seed(A.seed); torch.manual_seed(A.seed)
dev_ = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(A.out, exist_ok=True)
LOG = open(os.path.join(A.out, "train.log"), "a")
def log(*a):
    s = time.strftime("%FT%T") + " " + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def jl(p): return [json.loads(l) for l in open(p) if l.strip()]
tr = jl(A.train); dv = jl(A.dev)
# ---- held-out and patient-disjointness assertions
hu = {l.strip() for l in open(A.heldout_uids) if l.strip()}; hp = {l.strip() for l in open(A.heldout_patients) if l.strip()}
assert len(hu) == 600 and len(hp) >= 594, (len(hu), len(hp))
hu600 = {l.split("\t")[0] for l in open(A.heldout600)} - {"consult_uid"}; assert hu600 == hu and len(hu600) == 600, "heldout600.tsv != heldout_uids.txt"
for r in tr + dv:
    assert r["uid"] not in hu and r["patient_key"] not in hp, "HELDOUT LEAK " + r["id"]
assert not ({r["patient_key"] for r in tr} & {r["patient_key"] for r in dv}), "train/dev patient overlap"
log("held-out assert passed: %d train windows, %d dev windows, %d held-out uids, %d held-out patients, none present" % (len(tr), len(dv), len(hu), len(hp)))
if A.smoke:
    tr = [r for r in tr if os.path.exists(os.path.join(A.audio, r["uid"], r["id"] + ".wav"))]
    ts_ok = [r for r in tr if len(r["segs"]) >= 2][:4]; rest = [r for r in tr if r not in ts_ok][:A.smoke - len(ts_ok)]
    tr = (ts_ok + rest)[:A.smoke]; dv = []
    log("SMOKE on %d windows, device %s" % (len(tr), dev_))
if A.dev_limit:
    dv = dv[:A.dev_limit]

fe = WhisperFeatureExtractor.from_pretrained(A.model)
tok = WhisperTokenizer.from_pretrained(A.model); ftok = WhisperTokenizerFast.from_pretrained(A.model)
norm = EnglishTextNormalizer(tok.english_spelling_normalizer)
SOT = tok.convert_tokens_to_ids("<|startoftranscript|>"); EN = tok.convert_tokens_to_ids("<|en|>"); TR = tok.convert_tokens_to_ids("<|transcribe|>")
NOTS = tok.convert_tokens_to_ids("<|notimestamps|>"); EOT = tok.eos_token_id; TS0 = tok.convert_tokens_to_ids("<|0.00|>")
def tsid(t): return TS0 + int(round(min(max(t, 0.0), 30.0) / 0.02))
def enc(text): return tok.encode(" " + text.strip(), add_special_tokens=False)
def enc_w(text, terms):
    """ids and per-token loss weights (A.w_clin on tokens overlapping a clinical-term span) for " "+text"""
    ids, w = span_weights(ftok, text, terms, A.w_clin); return ids, w
def encode_ids_w(r, use_ts):
    terms = term_list(r)
    if use_ts and r.get("segs"):
        ids = [EN, TR]; w = [1.0, 1.0]
        for s in r["segs"]:
            i2, w2 = enc_w(s["text"], terms); ids += [tsid(s["t0"])] + i2 + [tsid(s["t1"])]; w += [1.0] + w2 + [1.0]
        return ids + [EOT], w + [1.0]
    i2, w2 = enc_w(r["text"], terms)
    return [EN, TR, NOTS] + i2 + [EOT], [1.0, 1.0, 1.0] + w2 + [1.0]
def encode_ids(r, use_ts):
    if use_ts and r.get("segs"):
        ids = [EN, TR]
        for s in r["segs"]:
            ids += [tsid(s["t0"])] + enc(s["text"]) + [tsid(s["t1"])]
        return ids + [EOT]
    return [EN, TR, NOTS] + enc(r["text"]) + [EOT]

class DS(torch.utils.data.Dataset):
    def __init__(s, recs, train=True):
        s.recs = [r for r in recs if len(encode_ids(r, True)) <= 440 and len(encode_ids(r, False)) <= 440]; s.train = train
    def __len__(s): return len(s.recs)
    def __getitem__(s, i):
        r = s.recs[i]
        x, sr = sf.read(os.path.join(A.audio, r["uid"], r["id"] + ".wav"), dtype="float32"); assert sr == 16000
        if x.ndim > 1: x = x.mean(1)
        feats = fe(x[:480000], sampling_rate=16000, return_tensors="np").input_features[0]
        use_ts = s.train and random.random() < A.p_ts
        ids, w = encode_ids_w(r, use_ts)
        return {"f": feats, "ids": ids, "w": w, "i": i}
def collate(b):
    f = torch.tensor(np.stack([x["f"] for x in b])); L = max(len(x["ids"]) for x in b)
    lab = torch.full((len(b), L), -100, dtype=torch.long); wt = torch.ones((len(b), L))
    for j, x in enumerate(b):
        lab[j, :len(x["ids"])] = torch.tensor(x["ids"]); lab[j, :2] = -100          # language and task tokens are inputs, not targets
        assert len(x["w"]) == len(x["ids"]); wt[j, :len(x["w"])] = torch.tensor(x["w"])
    return f, lab, wt
class EvalDS(torch.utils.data.Dataset):
    def __init__(s, items): s.items = items
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        x, sr = sf.read(s.items[i], dtype="float32")
        if x.ndim > 1: x = x.mean(1)
        return torch.tensor(fe(x[:480000], sampling_rate=16000, return_tensors="np").input_features[0])

model = WhisperForConditionalGeneration.from_pretrained(A.model, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev_)
model.config.forced_decoder_ids = None
if dev_ == "cuda":
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
log("model", A.model, "params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), "device", dev_)

@torch.no_grad()
def decode_paths(paths, bs=32, nw=4):
    model.eval(); model.config.use_cache = True; hyps = []
    dl = torch.utils.data.DataLoader(EvalDS(paths), batch_size=bs, num_workers=nw if dev_ == "cuda" else 0)
    for f in dl:
        with torch.autocast(dev_, dtype=torch.bfloat16, enabled=(dev_ == "cuda")):
            g = model.generate(input_features=f.to(dev_), language="en", task="transcribe", return_timestamps=False, max_new_tokens=220, num_beams=1, do_sample=False)
        hyps += tok.batch_decode(g, skip_special_tokens=True)
    model.config.use_cache = False; model.train()
    return [h.strip() for h in hyps]
def wer_of(refs, hyps):
    R, Hh = [], []
    for r, h in zip(refs, hyps):
        rn = norm(r).strip()
        if rn: R.append(rn); Hh.append(norm(h).strip())
    return jiwer.wer(R, Hh) if R else float("nan")
def found(key, hyp_norm):
    kt = [t for t in norm(key).split() if t]; ht = hyp_norm.split()
    if not kt: return None
    k = "".join(kt); n = len(kt); best = 0
    for L in range(max(1, n - 1), n + 2):
        for a in range(0, max(1, len(ht) - L + 1)):
            best = max(best, fuzz.ratio(k, "".join(ht[a:a + L])))
    return best >= 72
dev_paths = [os.path.join(A.audio, r["uid"], r["id"] + ".wav") for r in dv]
ls_items = []
if os.path.exists(os.path.join(A.ls, "refs.jsonl")):
    ls_items = jl(os.path.join(A.ls, "refs.jsonl"))
def evaluate(step, tag):
    t0 = time.time(); out = {"step": step, "tag": tag}
    if dv:
        hy = decode_paths(dev_paths)
        out["dev_wer"] = round(wer_of([r["text"] for r in dv], hy), 5)
        hn = [norm(h) for h in hy]; tp = pos = 0
        for r, h in zip(dv, hn):
            for a in r["labs"]:
                if a.get("key") and a["status"] in ("already_correct", "replaced_term_span", "replaced_heard_with_canonical", "heard_in_text_kept"):
                    f = found(a["key"], h)
                    if f is not None: pos += 1; tp += int(f)
        out["clin_recall"] = round(tp / max(1, pos), 4); out["clin_n"] = pos
        with open(os.path.join(A.out, "dev_hyp_%s.jsonl" % tag), "w") as f:
            for r, h in zip(dv, hy): f.write(json.dumps({"id": r["id"], "ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
    if ls_items:
        hy = decode_paths([os.path.join(A.ls, x["wav"]) for x in ls_items])
        out["ls_wer"] = round(wer_of([x["text"] for x in ls_items], hy), 5)
    out["eval_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(A.out, "evals.jsonl"), "a") as f: f.write(json.dumps(out) + "\n")
    log("EVAL", json.dumps(out)); return out

def save(name, with_pt=False):
    d = os.path.join(A.out, name); model.config.use_cache = True
    model.save_pretrained(d, safe_serialization=True); fe.save_pretrained(d); tok.save_pretrained(d)
    if with_pt: torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(A.out, name + ".pt"))
    model.config.use_cache = False; log("saved", d, "pt" if with_pt else "")

ds = DS(tr, True)
log("train windows %d (after token-length filter), hours %.1f" % (len(ds), sum(r["dur"] for r in ds.recs) / 3600))
if A.smoke:
    # tokenisation round trip on both formats
    for r in ds.recs[:6]:
        for u in (False, True):
            ids = encode_ids(r, u); txt = tok.decode(ids, skip_special_tokens=True).strip()
            assert txt == (" ".join(s["text"] for s in r["segs"]) if (u and r.get("segs")) else r["text"]).strip() or norm(txt) == norm(r["text"]), (txt, r["text"])
    log("tokenisation round trip ok (no-timestamp and timestamp formats)")
has_clin = [any(t.lower() in r["text"].lower() for t in term_list(r)) for r in ds.recs]
class OSSampler(torch.utils.data.Sampler):
    """each epoch: every window once, windows that contain a labelled clinical term A.os times; reshuffled per epoch"""
    def __init__(s): s.ep = 0; s.n = len(ds.recs) + (A.os - 1) * sum(has_clin)
    def __len__(s): return s.n
    def __iter__(s):
        rnd = random.Random(A.seed + s.ep); s.ep += 1
        idx = [i for i, c in enumerate(has_clin) for _ in range(A.os if c else 1)]; rnd.shuffle(idx); return iter(idx)
log("oversampling: %d / %d windows contain a labelled clinical term, x%d -> %d samples per epoch; loss weight x%.1f on term-span tokens" % (sum(has_clin), len(ds.recs), A.os, len(OSSampler()), A.w_clin))
dl = torch.utils.data.DataLoader(ds, batch_size=A.bs, sampler=OSSampler(), drop_last=True, num_workers=(A.workers if not A.smoke or dev_ == "cuda" else 0), collate_fn=collate, persistent_workers=False, prefetch_factor=4 if A.workers and not A.smoke else None)
steps_per_epoch = len(dl) // A.accum
total = int(math.ceil(steps_per_epoch * A.epochs)) if not A.smoke else max(1, A.max_steps or 6)
if A.max_steps and not A.smoke: total = min(total, A.max_steps)
warm = max(1, int(A.warmup * total))
eval_at = sorted({int(round(total * k / A.evals)) for k in range(1, A.evals + 1)}) if not A.smoke else []
log("total optimiser steps %d warmup %d eval steps %s" % (total, warm, eval_at))
nd = [p for n, p in model.named_parameters() if p.ndim < 2 or "layer_norm" in n or "bias" in n]; dd = [p for n, p in model.named_parameters() if not (p.ndim < 2 or "layer_norm" in n or "bias" in n)]
SGD_SMOKE = bool(A.smoke) and dev_ == "cpu" and "tiny" not in A.model   # CPU forward/backward check of the real turbo: no Adam state (RAM)
opt = torch.optim.SGD(model.parameters(), lr=A.lr) if SGD_SMOKE else torch.optim.AdamW([{"params": dd, "weight_decay": 0.01}, {"params": nd, "weight_decay": 0.0}], lr=A.lr, betas=(0.9, 0.98), eps=1e-6, fused=(dev_ == "cuda"))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
base = None
if not A.smoke:
    base = evaluate(0, "base")
    guard_ls = (base.get("ls_wer") or 0) * A.guard if base.get("ls_wer") is not None else None
    log("base dev_wer", base.get("dev_wer"), "ls_wer", base.get("ls_wer"), "guard limit", guard_ls)
best = {"dev_wer": 1e9}; step = 0; losses = []; t_start = time.time(); model.train(); first_loss = None; last_loss = None
done = False
for ep in range(int(math.ceil(A.epochs)) if not A.smoke else 1000):
    for bi, (f, lab, wt) in enumerate(dl):
        f = f.to(dev_); lab = lab.to(dev_); wt = wt.to(dev_)
        with torch.autocast(dev_, dtype=torch.bfloat16, enabled=(dev_ == "cuda")):
            lg = model(input_features=f, labels=lab).logits
        ce = torch.nn.functional.cross_entropy(lg.float().transpose(1, 2), lab, ignore_index=-100, reduction="none")   # [B, L]; 0 where label == -100
        valid = (lab != -100).float(); loss = (ce * wt).sum() / valid.sum()    # weighted sum over the usual token count (non-clinical tokens keep scale 1)
        assert torch.isfinite(loss), "non-finite loss"
        (loss / A.accum).backward(); losses.append(loss.item())
        if (bi + 1) % A.accum == 0:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); assert torch.isfinite(gn), "non-finite grad"
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            ml = float(np.mean(losses[-A.accum:])); first_loss = ml if first_loss is None else first_loss; last_loss = ml
            if step % 10 == 0 or A.smoke or step == 1:
                el = time.time() - t_start; log("step %d/%d ep %.2f loss %.4f gnorm %.2f lr %.2e %.2fs/step eta %.0f min" % (step, total, step / steps_per_epoch if steps_per_epoch else 0, ml, gn, sched.get_last_lr()[0], el / step, (total - step) * el / step / 60))
            if os.path.exists(os.path.join(A.out, "STOP")): log("STOP file: finishing early"); done = True
            if step in eval_at:
                e = evaluate(step, "s%d" % step)
                ok = guard_ls is None or e.get("ls_wer") is None or e["ls_wer"] <= guard_ls
                e["guard_ok"] = ok
                if ok and e.get("dev_wer", 1e9) < best["dev_wer"]:
                    best = dict(e); save("best", with_pt=True); json.dump(best, open(os.path.join(A.out, "best.json"), "w"))
                elif not ok: log("GUARD: ls_wer %.4f > limit %.4f, step %d not eligible for best" % (e["ls_wer"], guard_ls, step))
            if step >= total: done = True
        if done: break
    if done: break
if A.smoke:
    log("SMOKE losses", [round(x, 3) for x in losses])
    assert all(np.isfinite(losses)), "non-finite loss in smoke"
    k = max(1, len(losses) // 3)
    if not SGD_SMOKE: assert np.mean(losses[-k:]) < np.mean(losses[:k]), "loss did not fall in smoke"
    log("SMOKE_OK first %.4f last %.4f" % (np.mean(losses[:k]), np.mean(losses[-k:]))); sys.exit(0)
save("final", with_pt=True)
if not os.path.exists(os.path.join(A.out, "best")):
    log("no guard-eligible eval: best := final"); best = {"note": "no eligible eval; final used", "step": step}; save("best", with_pt=True); json.dump(best, open(os.path.join(A.out, "best.json"), "w"))
json.dump({"steps": step, "base": base, "best": best, "sec": round(time.time() - t_start)}, open(os.path.join(A.out, "TRAIN_SUMMARY.json"), "w"), indent=1)
log("TRAIN_DONE")
