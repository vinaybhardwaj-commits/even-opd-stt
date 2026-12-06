# stage 1: audio voters (+ Sarvam judge and Claude context check only when the audio quorum is reached). resumable: jury_raw.jsonl
import jl,lexmod,json,os,sys,random,re,time,hashlib,threading,collections
from concurrent.futures import ThreadPoolExecutor
from rapidfuzz import fuzz
W=jl.W; R=lexmod.R
CAP_STOP=float(os.environ.get("CAP_STOP","8500"))
LIMIT=int(os.environ.get("LIMIT","100000")); WORKERS=int(os.environ.get("WORKERS","8"))
L,alias=lexmod.build(); words=[w for w in L if len(w)>=6 and not lexmod.common(w) and L[w]["type"]=="drug"]
HIST={}
for hp in (R+"/nextevent-v2-20261205/history.jsonl",R+"/nextevent-20261205/history.jsonl"):
    for l in open(hp):
        h=json.loads(l); HIST[h["consult_uid"]]=h
FAM={"hydrogen":"google","neon":"google","carbon":"google","voxtral":"mistral","saaras":"sarvam","mini":"local"}
GEM={"hydrogen":"gemini-4-hydrogen","neon":"gemini-4-neon","carbon":"gemini-4-carbon"}
def clean(s): return lexmod.norm(s)
def variants(c):
    v={c["word"]}|set(c.get("heard") or [])|set(c.get("aliases") or [])
    return [x for x in v if x and len(clean(x))>=3]
def same(a,b): return lexmod.equiv(a,b,alias)
def decoy(span):
    rnd=random.Random(span["span_id"]); vs=[x for c in span["candidates"] for x in variants(c)]
    ty="drug"
    for _ in range(200):
        w=rnd.choice(words)
        if all(fuzz.ratio(w,clean(x))<55 and not same(w,x) for x in vs): return w.capitalize()
    return "Zolpitrix"
PROMPT="""You are listening to a short clip (about 20 seconds) from a doctor-patient consultation at a hospital in India. Speech may be English, Kannada, Hindi, Telugu or Tamil, often mixed in one sentence. Drug and test names are usually spoken in English or as brand names.

Task A: list every drug name, medical test or procedure name, and diagnosis name that you actually hear spoken, written in Latin letters as the speaker said it. Do not guess. If you hear none, return an empty list.
Task B: for each numbered candidate term below, say whether it was spoken in this clip: "yes" if you clearly heard it (brand or generic name both count), "unsure" if you heard something that might be it, otherwise "no". The list came from other sources and many candidates were NOT said, so "no" is the correct and expected answer for many. Never answer from context or likelihood; answer only from what you hear. If the clip has no speech, answer "no" for every candidate.

Return ONLY this JSON, no other text and no markdown fences:
{"heard":[{"word":<string>,"type":"drug"|"test"|"dx"}],"candidates":[{"id":<number>,"spoken":"yes"|"no"|"unsure"}]}

Candidates:
"""
def cand_lines(span,dec):
    out=[]
    for i,c in enumerate(span["candidates"],1):
        alt=[x for x in (c.get("heard") or []) if clean(x)!=clean(c["word"])][:3]
        out.append(f'{i}. {c["word"]}'+(f' (may also sound like: {", ".join(alt)})' if alt else ""))
    out.append(f'{len(span["candidates"])+1}. {dec}')
    return "\n".join(out)
def parse_votes(text,span,dec):
    j=jl.jparse(text); n=len(span["candidates"])
    sp={int(x["id"]):str(x.get("spoken","no")).lower() for x in j.get("candidates",[]) if str(x.get("id","")).isdigit()}
    heard=[str(x.get("word","")) for x in j.get("heard",[]) if isinstance(x,dict)]
    votes=[]
    for i,c in enumerate(span["candidates"],1):
        b=sp.get(i,"no")
        a=any(same(h,x) for h in heard for x in variants(c))
        v="yes" if b=="yes" or (a and b!="no") else ("unsure" if b=="unsure" or a else "no")
        votes.append(v)
    return dict(votes=votes,heard=heard,decoy_hit=sp.get(n+1,"no")=="yes")
def audio_voter(name,span,mp3,dec):
    prompt=PROMPT+cand_lines(span,dec)
    for att in range(2):
        try:
            if name in GEM:
                tx,a,b=jl.gemini(GEM[name],mp3,prompt,max_out=8000); inr=jl.tok_cost(GEM[name],a,b); jl.log_spend("vertex",GEM[name],inr,span=span["span_id"],tin=a,tout=b)
            else:
                tx,a,b=jl.converse("mistral.voxtral-small-24b-2507",[{"audio":{"format":"mp3","source":{"bytes":mp3}}},{"text":prompt}],max_tokens=700); inr=jl.tok_cost("voxtral",a,b); jl.log_spend("bedrock","voxtral",inr,span=span["span_id"],tin=a,tout=b)
            r=parse_votes(tx,span,dec); r["tin"]=a; r["tout"]=b; return r
        except Exception as e: err=repr(e)[:160]
    return dict(error=err)
# ---- text voters
def text_has(text,c):
    t=clean(text)
    if not t: return False
    for x in variants(c):
        x=clean(x)
        if len(x)>=5 and fuzz.partial_ratio(x,t)>=88: return True
        if len(x)<5 and re.search(r"\b"+re.escape(x)+r"\b",t): return True
    toks=lexmod.tokens(text)
    for x in variants(c):
        for tk in toks:
            if len(tk)>=5 and same(tk,x): return True
    return False
def sarvam_sync(mp3,mode):
    import io,subprocess
    wav=subprocess.run(["ffmpeg","-v","error","-i","pipe:0","-ac","1","-ar","16000","-f","wav","-"],input=mp3,capture_output=True,timeout=60).stdout
    sys.path.insert(0,os.path.expanduser("~/dev/eta-lab-run/kit"))
    from reb import sarvam_lane as sl
    for att in range(3):
        try:
            j,_=jl.gateway().call_form("/speech-to-text",{"model":sl.STT_MODEL,"mode":mode},"file","chunk.wav",wav,"audio/wav",timeout=90)
            jl.log_spend("sarvam_stt","saaras:v4/"+mode,len(wav)/32000/3600*jl.SARVAM_STT_INR_PER_HOUR,secs=round(len(wav)/32000,1))
            return j.get("transcript","") or ""
        except Exception as e: err=str(e)[:100]; time.sleep(2*(att+1))
    return None
def text_voters(span,mp3):
    out={}; extra={}
    if span["kind"]=="transcript":
        out["saaras"]=dict(votes=["yes" if "S" in c["by"] else "no" for c in span["candidates"]],heard=[w for c in span["candidates"] if "S" in c["by"] for w in c["heard"]])
        out["mini"]=dict(votes=["yes" if "M" in c["by"] else "no" for c in span["candidates"]],heard=[w for c in span["candidates"] if "M" in c["by"] for w in c["heard"]])
    else:
        cm=sarvam_sync(mp3,"codemix"); nat=sarvam_sync(mp3,"transcribe"); en=sarvam_sync(mp3,"translate")
        extra=dict(saaras_codemix=cm,saaras_native=nat,saaras_en=en)
        if cm is None and nat is None and en is None: out["saaras"]=dict(error="sarvam failed")
        else:
            txt=" ".join(x for x in (cm,en) if x)
            if nat and not jl.is_latin_text(nat):
                try: txt+=" "+jl.translit(nat)
                except Exception: pass
            out["saaras"]=dict(votes=["yes" if text_has(txt,c) else "no" for c in span["candidates"]],heard=[])
    return out,extra
# ---- quorum
def tally(span,voters):
    n=len(span["candidates"]); res=[]
    for k in range(n):
        y=[];no=[];u=[]
        for name,v in voters.items():
            if "votes" not in v or v.get("decoy_hit"): continue
            x=v["votes"][k]
            (y if x=="yes" else u if x=="unsure" else no).append(name)
        fam=lambda L:{FAM[x] for x in L}
        state="open"
        if len(y)>=3 and len(fam(y))>=2: state="yes"
        elif len(no)>=3 and len(fam(no))>=2 and not y: state="no"
        res.append(dict(state=state,yes=y,no=no,unsure=u))
    return res
def agree_conflict(t):  # a yes-cluster alongside a cluster with >=2 yes (different words) is fine: independent clusters
    return False
def need_extra(t): return any(x["state"]=="yes" for x in t)
def run_span(span):
    mp3=open(f"{W}/audio/{span['span_id']}.mp3","rb").read()
    dec=decoy(span)
    rec=dict(span_id=span["span_id"],decoy=dec,voters={},ts=time.strftime("%FT%T"))
    tv,extra=text_voters(span,mp3); rec["extra"]=extra
    with ThreadPoolExecutor(3) as ex:
        fh=ex.submit(audio_voter,"hydrogen",span,mp3,dec); fn=ex.submit(audio_voter,"neon",span,mp3,dec); fv=ex.submit(audio_voter,"voxtral",span,mp3,dec)
        rec["voters"]["hydrogen"]=fh.result(); rec["voters"]["neon"]=fn.result(); rec["voters"]["voxtral"]=fv.result()
    rec["voters"].update(tv)
    h,n=rec["voters"]["hydrogen"],rec["voters"]["neon"]
    split=("votes" not in h) or ("votes" not in n) or h["votes"]!=n["votes"] or h.get("decoy_hit") or n.get("decoy_hit")
    if split: rec["voters"]["carbon"]=audio_voter("carbon",span,mp3,dec)
    rec["tally"]=tally(span,rec["voters"])
    if need_extra(rec["tally"]):
        win=[c for c,t in zip(span["candidates"],rec["tally"]) if t["state"]=="yes"]
        rec["sarvam_judge"]=sarvam_judge(span,rec,win)
        rec["context"]=context_check(span,rec,win)
    return rec
INDIC=re.compile(r"[ऀ-෿]")
def sarvam_judge(span,rec,win):
    v=span.get("versions") or {}; ex=rec.get("extra") or {}
    A=v.get("saaras_native") or ex.get("saaras_native") or ""; B=v.get("mini_native") or ex.get("saaras_codemix") or ""
    if not (INDIC.search(A) or INDIC.search(B)): return dict(status="n/a_english")
    terms=[c["word"] for c in win]
    prompt=("You are an expert in spoken Kannada, Hindi, Telugu and Tamil as used in Indian hospital consultations (code-mixed with English).\n"
      "Below are two competing machine transcripts (A and B) of the same ~20 second span of a doctor-patient consultation. They may disagree on clinical words.\n"
      f"Version A: {A[:1200]}\nVersion B: {B[:1200]}\n"
      f"Candidate clinical words under review: {json.dumps(terms,ensure_ascii=False)}\n"
      "Tasks: (1) which version reads as more natural speech in the language in this context (A, B, both, neither). (2) for each candidate word, is it a sensible fit for where such a word appears in the sentence (fits, does_not_fit, not_present).\n"
      'Return ONLY JSON: {"natural":"A|B|both|neither","candidates":[{"term":<string>,"verdict":"fits|does_not_fit|not_present"}]}')
    try:
        r=jl.sarvam_chat({"model":"sarvam-105b","messages":[{"role":"user","content":prompt}],"max_tokens":9000})
        u=r.get("usage",{}); jl.log_spend("sarvam_llm","sarvam-105b",jl.tok_cost("sarvam-105b",u.get("prompt_tokens",0),u.get("completion_tokens",0)),span=span["span_id"],tin=u.get("prompt_tokens",0),tout=u.get("completion_tokens",0))
        txt=r["choices"][0]["message"].get("content") or ""
        j=jl.jparse(txt); vd={x.get("term"):x.get("verdict") for x in j.get("candidates",[])}
        return dict(status="ok",natural=j.get("natural"),verdicts=vd,disputes=[t for t,x in vd.items() if x=="does_not_fit"])
    except Exception as e: return dict(status="error",err=repr(e)[:150],disputes=[])
def hist_text(u):
    h=HIST.get(u)
    if not h: return None
    d=set();dx=set();tt=set()
    for m in h.get("prior_medications",[]): d|=set(m.get("drugs",[]))
    d|=set(h.get("current_medications_120d",[]))
    for m in h.get("prior_diagnoses",[]): dx|=set(m.get("dx",[]))
    for m in h.get("prior_tests",[]): tt|=set(m.get("tests",[]))
    return dict(drugs=sorted(d)[:60],diagnoses=sorted(dx)[:40],tests=sorted(tt)[:40],age=h.get("age_years"),sex=h.get("sex"))
def context_check(span,rec,win):
    h=hist_text(span["consult_uid"]); v=span.get("versions") or {}; ex=rec.get("extra") or {}
    eng=v.get("saaras_en") or ex.get("saaras_en") or ex.get("saaras_codemix") or ""
    terms=[c["word"] for c in win]
    prompt=("A speech panel agrees that these clinical words were spoken in a 20 second span of an Indian outpatient consultation. "
      "You check whether each word is clinically plausible given the patient's pre-consult history and the English rendering of the span. "
      "You may only OBJECT (lower confidence); you never add words. Object only on a concrete contradiction or implausibility, for example a drug or test that makes no sense for this patient or for what is being discussed. Absence from the history is NOT an objection.\n"
      f"Patient history: {json.dumps(h) if h else 'not available'}\nEnglish rendering of the span: {eng[:1500] or 'not available'}\nWords: {json.dumps(terms)}\n"
      'Return ONLY JSON: {"words":[{"term":<string>,"objects":true|false,"reason":<short string>}]}')
    try:
        tx,a,b=jl.converse("global.anthropic.claude-sonnet-5-5",[{"text":prompt}],max_tokens=700)
        jl.log_spend("bedrock","sonnet",jl.tok_cost("sonnet",a,b),span=span["span_id"],tin=a,tout=b)
        j=jl.jparse(tx); ob=[x.get("term") for x in j.get("words",[]) if x.get("objects") is True]
        return dict(status="ok",objections=ob,detail=j.get("words"),history=bool(h))
    except Exception as e: return dict(status="error",err=repr(e)[:150],objections=[])
if __name__=="__main__":
    spans=[json.loads(l) for l in open(W+"/spans.jsonl")]
    have=set()
    if os.path.exists(W+"/jury_raw.jsonl"):
        for l in open(W+"/jury_raw.jsonl"): have.add(json.loads(l)["span_id"])
    todo=[s for s in spans if s["span_id"] not in have and os.path.exists(f"{W}/audio/{s['span_id']}.mp3")][:LIMIT]
    print("todo",len(todo),"already",len(have),"spent",round(jl.spent_inr(),1),flush=True)
    lk=threading.Lock(); stop=[False]; n=[0]
    def one(s):
        if stop[0] or jl.spent_inr()>=CAP_STOP: stop[0]=True; return
        try: rec=run_span(s)
        except Exception as e: rec=dict(span_id=s["span_id"],error=repr(e)[:200])
        with lk:
            open(W+"/jury_raw.jsonl","a").write(json.dumps(rec,ensure_ascii=False)+"\n"); n[0]+=1
            if n[0]%25==0: print(n[0],"spent",round(jl.spent_inr(),1),time.strftime("%T"),flush=True)
    with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(one,todo))
    print("finished",n[0],"spent",round(jl.spent_inr(),1),"stopped_on_cap",stop[0])
