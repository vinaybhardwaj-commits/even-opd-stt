"""GPU node. Per utterance, with the BASE model (the base model is itself the CTC aligner):
 1. F3: choose the target segmentation = the one the base model scores best (tok.Tok.lattice: CTC Viterbi over all valid piece paths). Fallback greedy longest-match only if no path exists; counted.
 2. per-token CTC NLL of the chosen segmentation, and greedy-decode CER of the base model vs the target text.
 3. segmentation agreement with the base model's own greedy decode on correctly decoded words (reported).
F4: NO relative 'drop worst 10%' and NO 'revert corrected span if the base model fits it worse' (a span corrected to a VERIFIED label term is accepted as is).
An utterance is dropped only on an ABSOLUTE alignment failure: nll/token > --max_nll, or base greedy CER vs target > --max_cer, plus unk tokens>5% or an implausible token rate. Every drop reason is counted
in data/align_report.json (with nll / cer percentiles so the thresholds can be audited). Writes data/train.jsonl, data/dev.jsonl (with chosen "ids"), data/public_ids.jsonl (FLEURS with ids), data/align_report.json."""
import os,sys,json,argparse,collections,time,difflib
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,torch,torch.nn.functional as F,soundfile as sf
from model_ctc import IndicCTC,Feat,Masks
from tok import Tok
from cer import cer
from numwords import PH,ph_index
ap=argparse.ArgumentParser(); ap.add_argument("--work",required=True); ap.add_argument("--base",required=True); ap.add_argument("--max_nll",type=float,default=5.0); ap.add_argument("--max_cer",type=float,default=0.85); ap.add_argument("--public",default=None); ap.add_argument("--margin",type=float,default=15.0,help="F9: replace a span if lattice logp(replaced) >= logp(original) - margin (nats)"); ap.add_argument("--win",type=float,default=4.0); ap.add_argument("--gain",type=float,default=0.0,help="F9: term must beat the median best-replacement score of CONTROL terms (terms that were not spoken here) by this many nats"); ap.add_argument("--n_pool",type=int,default=6); ap.add_argument("--M",type=float,default=4.0,help="F9 control-ranked test: term must beat ALL --n_ctrl length-matched other-patient controls by M nats"); ap.add_argument("--n_ctrl",type=int,default=20); ap.add_argument("--len_tol",type=int,default=2); a=ap.parse_args()
W=a.work.rstrip("/")+"/"; dev=os.environ.get("DEV","cuda")
m=IndicCTC(); m.load_state_dict(torch.load(a.base,map_location="cpu")); m.to(dev).eval(); Fe=Feat(dev); K=Masks(dev); toks={l:Tok(l,K.vocab) for l in ("kn","hi","te")}
U=[json.loads(l) for l in open(W+"data/utts.jsonl")]; rep=collections.Counter()
for u in U: u["path"]="%sdata/audio/%s/%s.flac"%(W,u["uid"],u["id"])
U=[u for u in U if os.path.exists(u["path"]) or rep.update(["missing_audio"])]
import random
POOL={l:sorted({v for u in U for lab in u.get("labs",[]) for v in lab["variants"]}) for l in ("kn","hi","te")}      # transliterated clinical terms of the whole dataset, per language: control candidates
if os.environ.get("ALIGN_STRIDE"):      # survival ESTIMATE: every k-th utterance of the full (consult-ordered) utts file
    U=U[::int(os.environ["ALIGN_STRIDE"])]; print("STRIDE sample",len(U),flush=True)
if os.environ.get("ALIGN_LABS"):       # CPU smoke: every utterance carrying a positive label + a seeded sample of the rest
    import random; _r=random.Random(7); _l=[u for u in U if u.get("labs")]; _o=[u for u in U if not u.get("labs")]; _r.shuffle(_o); U=_l+_o[:int(os.environ["ALIGN_LABS"])]; print("SMOKE labelled",len(_l),"+ others",len(U)-len(_l),flush=True)
if os.environ.get("ALIGN_LIMIT"):      # CPU smoke only: a seeded subset (train + dev), numbers/fill consults included
    import random; _r=random.Random(7); n_=int(os.environ["ALIGN_LIMIT"]); _t=[u for u in U if u["split"]=="train"]; _d=[u for u in U if u["split"]!="train"]; _r.shuffle(_t); _r.shuffle(_d); U=_t[:n_]+_d[:max(10,n_//4)]
    print("SMOKE subset",len(U),flush=True)
CORR=[]; DEC=[]
if os.environ.get("ALIGN_SKIPLABS"):
    for u in U: u["labs"]=[]       # survival-count run only: the positive-label search is calibrated separately
PK={json.loads(l)["consult_uid"]:json.loads(l)["patient_key"] for l in open(W+"data/index.jsonl")}
CPOOL=json.load(open(W+"data/control_pool.json"))
def decide(u,lpn,tk):
    """F8 + F9 on one utterance, against the base CTC model (lattice Viterbi log-likelihood = alignment score). Sets u['text'], u['text_pre'], u['corrected'], logs to CORR/DEC."""
    words=u["text_tpl"].split(); slots=u["slots"]; choice=["native"]*len(slots)
    def render(ws,ch): return " ".join((slots[ph_index(w)][ch[ph_index(w)]] or slots[ph_index(w)]["native"]) if PH.fullmatch(w) else w for w in ws)
    def sc(ws,ch):
        ids,info=tk.lattice(render(ws,ch),lpn); return None if info["fallback"] else info["logp"]
    base=sc(words,choice)
    for k,sl in enumerate(slots):                                   # F8: native vs English-spoken number form (and v2: the best of up to 3 IndicXlit forms of a clinical word), chosen by the audio
        for key in ("english","alt"):
            if sl.get(key) and base is not None:
                c2=list(choice); c2[k]=key; v=sc(words,c2)
                if v is not None and v>base: choice=c2; base=v
    u["num_slots"]=sum(1 for sl in slots if not sl.get("clin")); u["num_english"]=sum(1 for sl,c in zip(slots,choice) if c=="english" and not sl.get("clin")); u["clin_slots"]=sum(1 for sl in slots if sl.get("clin")); u["clin_slot_nonfirst"]=sum(1 for sl,c in zip(slots,choice) if sl.get("clin") and c!="native"); orig_text=render(words,choice); applied=False
    def times(ws):
        L=[max(1,len(render([w],choice).replace(" ",""))) for w in ws]; tot=float(sum(L)); c=0; tc=[]; tb=[0.0]
        for l in L: tc.append((c+l/2)/tot*u["dur"]); c+=l; tb.append(c/tot*u["dur"])
        return tc,tb
    def best_replace(ws,variants,t_rel,cur):
        tc,tb=times(ws); win=[i for i,w in enumerate(ws) if abs(tc[i]-t_rel)<=a.win and not PH.fullmatch(w)]; best=None; n=0
        for i in win:
            for j in range(i+1,min(i+4,len(ws))+1):
                if any(PH.fullmatch(x) for x in ws[i:j]): break
                for v,kind in variants:
                    new=ws[:i]+v.split()+ws[j:]
                    if new==ws: continue
                    n+=1; sv=sc(new,choice)
                    if sv is None: continue
                    d=sv-cur
                    if best is None or d>best["d"]: best={"d":round(d,2),"i":i,"j":j,"new":new,"before":" ".join(ws[i:j]),"after":v,"kind":kind}
        return best,n,len(win)
    def best_insert(ws,variants,t_rel,cur):
        tc,tb=times(ws); pos=[p for p in range(len(ws)+1) if abs(tb[p]-t_rel)<=a.win]; best=None
        for p in pos:
            for v,kind in variants:
                new=ws[:p]+v.split()+ws[p:]; sv=sc(new,choice)
                if sv is None: continue
                d=sv-cur
                if best is None or d>best["d"]: best={"d":round(d,2),"p":p,"new":new,"after":v,"kind":kind}
        return best,len(pos)
    for lab in sorted(u["labs"],key=lambda x:x["t_rel"]):
        ev={"uid":u["uid"],"id":u["id"],"term":lab["term"],"type":lab["type"],"jury":lab["jury"],"lang":u["lang"],"margin":a.margin}
        cur=sc(words,choice)
        if cur is None: ev["outcome"]="skipped"; ev["reason"]="original_unalignable"; CORR.append(ev); continue
        tv=[(v,"term") for v in lab["variants"]]; variants=tv+([(lab["heard_variant"],"heard")] if lab.get("heard_variant") else [])
        _rend=" "+render(words,choice)+" "; _forms={str(sl[k]).strip() for sl in slots for k in ("native","english","alt") if sl.get(k)}   # refuter fix (a): test the RENDERED text and every slot form, not the template, so a term sitting in a placeholder slot is not written over its neighbour
        if any(((" "+v+" ") in _rend) or (v.strip() in _forms) or (v.strip() in " ".join(words).split()) or ((" "+v+" ") in (" "+" ".join(words)+" ")) for v,_ in tv): ev["outcome"]="already_correct"; ev["reason"]="term_already_in_text"; CORR.append(ev); continue
        best,ncand,nwin=best_replace(words,variants,lab["t_rel"],cur); ev["n_cand"]=ncand; ev["n_win_words"]=nwin
        if best: ev.update({"best_d":best["d"],"best_before":best["before"],"best_after":best["after"],"best_kind":best["kind"]})
        # CONTROLS: the same search with terms that were NOT said here (the consult's negative-label terms + random clinical terms of the dataset). Total log-likelihood alone is biased
        # (removing words always raises it), so the term must also beat what an arbitrary term achieves at this spot.
        own=set(lab["variants"]); ownt=" ".join(x["term"].lower() for x in u["labs"]); L=[len("".join(v.split())) for v in lab["variants"]]; pk=PK.get(u["uid"])
        cand=[c for c in CPOOL[u["lang"]] if pk not in c["pk"] and c["native"] not in own and c["term"] not in ownt and any(abs(c["len"]-x)<=a.len_tol for x in L)]
        rr=random.Random(u["id"]+lab["term"]); rr.shuffle(cand); ctrl=cand[:a.n_ctrl]; cd=[]
        for c in ctrl:
            db,_,_=best_replace(words,[(c["native"],"term")],lab["t_rel"],cur); cd.append(db["d"] if db else None); DEC.append({"uid":u["uid"],"id":u["id"],"control":c["term"],"best_d":db["d"] if db else None})
        ev["ctrl_n"]=len(ctrl); ev["ctrl_ds"]=cd; ev["ctrl_pool_avail"]=len(cand); cmax=max([x for x in cd if x is not None],default=-1e9); ev["ctrl_max"]=cmax if cmax>-1e9 else None
        if best: ev["gain"]=round(best["d"]-cmax,2) if cmax>-1e9 else None
        if best and best["d"]>=-a.margin and len(ctrl)>=a.n_ctrl and (a.M is None or best["d"]-cmax>=a.M):
            words=best["new"]; ev["outcome"]="replaced"; applied=True; CORR.append(ev); continue
        if len(ctrl)<a.n_ctrl: ev["ctrl_short"]=True
        if lab["jury"]!="settled_yes":
            ev["outcome"]="skipped"; ev["reason"]=("no_span_within_margin_or_control_rank" if best else "no_candidate_span")+"_jury_"+lab["jury"]; CORR.append(ev); continue
        ib,npos=best_insert(words,tv,lab["t_rel"],cur)
        if ib is None: ev["outcome"]="skipped"; ev["reason"]="insert_unalignable_or_no_position"; CORR.append(ev); continue
        words=ib["new"]; ev.update({"outcome":"inserted","insert_d":ib["d"],"insert_after":ib["after"]}); applied=True; CORR.append(ev)
    u["text"]=render(words,choice); u["text_pre"]=orig_text if applied else None; u["corrected"]=applied
def process(items):
    """sets u['ids'], u['nll_per_tok'], u['base_cer'], u['seg_secs'], agreement counters; returns nothing"""
    order=sorted(range(len(items)),key=lambda k:items[k]["dur"]); i=0; t0=time.time()
    while i<len(order):
        b=[];s=0
        while i<len(order) and (s+items[order[i]]["dur"]<=300 or not b): b.append(order[i]); s+=items[order[i]]["dur"]; i+=1
        wavs=[sf.read(items[k]["path"],dtype="float32")[0] for k in b]
        with torch.no_grad():
            ft,fl=Fe(wavs)
            with torch.autocast("cuda" if dev=="cuda" else "cpu",dtype=torch.bfloat16,enabled=(dev=="cuda")): lg,ol=m(ft,fl)
            lp=K.lang_logprobs(lg.float(),[items[k]["lang"] for k in b])
            for j,k in enumerate(b):
                u=items[k]; T=int(ol[j]); tk=toks[u["lang"]]; lpn=lp[j,:T].double().cpu().numpy()
                if "text_tpl" in u: tc0=time.time(); decide(u,lpn,tk); u["decide_secs"]=time.time()-tc0
                ts=time.time(); u["ids"],info=tk.lattice(u["text"],lpn); u["seg_secs"]=time.time()-ts; u["seg_fallback"]=info["fallback"]
                g=torch.unique_consecutive(lp[j,:T].argmax(-1)).tolist(); g=[q for q in g if q!=256]; u["base_cer"]=cer(u["text"],tk.decode(g)) if u.get("check_cer",True) else 0.0
                # agreement of the chosen segmentation with the base model's own greedy segmentation, on correctly decoded words
                gw=tk.word_groups(g); cw=tk.word_groups(u["ids"]); sm=difflib.SequenceMatcher(None,[x[0] for x in gw],[x[0] for x in cw],autojunk=False); nc=ns=0
                for tag,i1,i2,j1,j2 in sm.get_opcodes():
                    if tag=="equal":
                        for d in range(i2-i1): nc+=1; ns+=int(gw[i1+d][1]==cw[j1+d][1])
                u["agree_words"]=(nc,ns)
            tg=torch.tensor([x for k in b for x in items[k]["ids"]]); tl=torch.tensor([len(items[k]["ids"]) for k in b])
            nll=F.ctc_loss(lp.transpose(0,1),tg,ol.cpu(),tl,blank=256,reduction="none",zero_infinity=False)
        for k,l in zip(b,nll.tolist()): items[k]["nll_per_tok"]=l/max(1,len(items[k]["ids"])) if np.isfinite(l) else 99.0
        print("processed",i,len(order),"%.0fs"%(time.time()-t0),flush=True)
process(U)
for u in U: u["tok_rate"]=len(u["ids"])/u["dur"]
rep["n_scored"]=len(U); rep["segmentation_fallback_greedy"]=sum(int(u["seg_fallback"]) for u in U)
sec=[u["seg_secs"] for u in U if not u["seg_fallback"]]; rep["seg_secs_per_utt_mean"]=round(float(np.mean(sec)),3) if sec else None; rep["seg_secs_per_utt_p95"]=round(float(np.percentile(sec,95)),3) if sec else None
aw=sum(u["agree_words"][0] for u in U); asw=sum(u["agree_words"][1] for u in U); au=[u for u in U if u["agree_words"][0]>0]
rep["agree_correct_words"]=aw; rep["agree_same_segmentation_words"]=asw; rep["agree_word_pct"]=round(100*asw/max(1,aw),1)
rep["agree_utts_with_correct_words"]=len(au); rep["agree_utts_all_same"]=sum(1 for u in au if u["agree_words"][0]==u["agree_words"][1]); rep["agree_utt_pct"]=round(100*rep["agree_utts_all_same"]/max(1,len(au)),1)
for l in ("kn","hi","te"):
    xs=[u for u in U if u["lang"]==l]
    if xs: rep["nll_pcts_"+l]=[round(float(x),2) for x in np.percentile([u["nll_per_tok"] for u in xs],[10,50,90,99])]; rep["cer_pcts_"+l]=[round(float(x),2) for x in np.percentile([u["base_cer"] for u in xs],[10,50,90,99])]
rep["corrected_spans_accepted"]=sum(1 for u in U if u.get("text_pre"))
with open(W+"data/align_scores.jsonl","w") as f:      # every scored utterance, so thresholds can be audited / re-applied offline
    for u in U: f.write(json.dumps({k:u[k] for k in ("id","uid","lang","split","dur","nll_per_tok","base_cer","tok_rate","seg_fallback","seg_secs","agree_words")})+"\n")
out=[]
for u in U:
    if u.get("corrected"): rep["corrected_segments"]+=1
    why=None
    if toks[u["lang"]].unk_frac(u["ids"])>0.05 or len(u["ids"])<2: why="unk"
    elif u["nll_per_tok"]>a.max_nll: why="alignment_nll_"+u["lang"]
    elif u["base_cer"]>a.max_cer: why="alignment_cer_"+u["lang"]
    elif not (1.0<=u["tok_rate"]<=11.5): why="token_rate"
    if why:
        rep["drop_"+why]+=1; rep["cdrop_"+why]+=int(bool(u.get("corrected"))); continue
    out.append(u)
rep["corrected_segments_dropped"]=sum(v for k,v in rep.items() if k.startswith("cdrop_"))
rep["dropped_alignment_total"]=sum(v for k,v in rep.items() if k.startswith("drop_"))
for sp in ("train","dev"):
    rows=[u for u in out if u["split"]==sp]
    with open(W+"data/%s.jsonl"%sp,"w") as f:
        for u in rows: f.write(json.dumps({k:u[k] for k in ("id","uid","lang","dur","text","path","nll_per_tok","ids")},ensure_ascii=False)+"\n")
    rep["kept_%s_utts"%sp]=len(rows); rep["kept_%s_hours"%sp]=round(sum(u["dur"] for u in rows)/3600,1)
if a.public and os.path.exists(a.public):          # FLEURS: segmentation only (no alignment drops; it is clean read speech)
    P=[json.loads(l) for l in open(a.public)]
    if os.environ.get("ALIGN_PUB_LIMIT"): P=P[::max(1,len(P)//int(os.environ["ALIGN_PUB_LIMIT"]))][:int(os.environ["ALIGN_PUB_LIMIT"])]
    for u in P: u["check_cer"]=False
    process(P)
    with open(W+"data/public_ids.jsonl","w") as f:
        for u in P: f.write(json.dumps({k:u[k] for k in ("id","uid","lang","dur","text","path","ids")},ensure_ascii=False)+"\n")
    rep["public_segmented"]=len(P); rep["public_fallback_greedy"]=sum(int(u["seg_fallback"]) for u in P)
with open(W+"data/corrections.jsonl","w") as f:
    for e in CORR: f.write(json.dumps(e,ensure_ascii=False)+"\n")
with open(W+"data/correction_decoys.jsonl","w") as f:
    for e in DEC: f.write(json.dumps(e,ensure_ascii=False)+"\n")
rep["labels_seen"]=len(CORR)
for e in CORR: rep["corr_"+e["outcome"]+("_"+e["reason"] if e.get("reason") else "")]+=1
rep["clin_slots"]=sum(u.get("clin_slots",0) for u in U); rep["clin_slots_audio_chose_other_form"]=sum(u.get("clin_slot_nonfirst",0) for u in U); rep["number_slots"]=sum(u.get("num_slots",0) for u in U); rep["number_slots_english_chosen"]=sum(u.get("num_english",0) for u in U)
dsec=[u["decide_secs"] for u in U if "decide_secs" in u and u["labs"]]; rep["decide_secs_per_labelled_utt_mean"]=round(float(np.mean(dsec)),2) if dsec else None
rep["tok_stats"]={l:dict(t.stats) for l,t in toks.items()}
json.dump(dict(rep),open(W+"data/align_report.json","w"),indent=1); print("ALIGN_DONE",dict(rep))
