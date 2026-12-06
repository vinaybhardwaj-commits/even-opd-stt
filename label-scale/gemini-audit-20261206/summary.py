import os,sys,json,math; sys.dont_write_bytecode=True
W=os.path.expanduser('~/oc/fable/gemini-audit-20261206/'); ENG=['saaras','ft_v2_nohint','mini_ctc_base','mini']
def wil(k,n):
    if n==0: return 'n/a'
    p=k/n;z=1.96;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d
    return '%.3f (%.3f-%.3f, %d/%d)'%(p,c-h,c+h,k,n)
def kappa(a,b):
    n=len(a)
    if n==0: return 'n/a'
    po=sum(x==y for x,y in zip(a,b))/n; pa=sum(a)/n; pb=sum(b)/n; pe=pa*pb+(1-pa)*(1-pb)
    return '%.3f'%((po-pe)/(1-pe)) if pe<1 else 'n/a'
L=['# Part B: audio spot audit (Gemini listens, engines blinded)\n','Method: 150 random held-out positive term mentions (seed 20261206; label final_spoken=yes, every engine has a transcript, audio on disk), audio t-25s..t+10s, four transcripts shuffled to A-D per item, unblinded after scoring. Recall = share of mentions where Gemini judged the transcript to contain the term. "heard" subset = items where Gemini also judged the term audible. Claude matcher = termmetrics-v2 m_full.\n']
for m in ('neon','carbon','medgemma','medgemma26b'):
    p=W+f'partB_{m}.json'
    if not os.path.exists(p): L.append(f'## {m}: pending\n'); continue
    d=json.load(open(p)); rp=W+f'partB_{m}_retry.json'
    if os.path.exists(rp):
        rv={x['i']:x for x in json.load(open(rp))['rows'] if x['verdict']}; d['rows']=[rv.get(x['i'],x) for x in d['rows']]
    R=[r for r in d['rows'] if r['verdict']]
    L.append(f"## {d['model']} (n scored {len(R)} of {d['n']}; pool {d['pool']}; skipped {d['skipped']})\n")
    L.append('| engine | recall, all (yes/total) | recall, unsure excluded | recall, term audible only | Claude matcher recall (same items) | agreement with Claude (yes/no only) | kappa |'); L.append('|---|---|---|---|---|---|---|')
    for e in ENG:
        ys=sum(r['verdict'].get(e)=='yes' for r in R); n=len(R)
        dec=[r for r in R if r['verdict'].get(e) in('yes','no')]; ys2=sum(r['verdict'][e]=='yes' for r in dec)
        au=[r for r in R if r['audible']=='yes']; ys3=sum(r['verdict'].get(e)=='yes' for r in au)
        cc=[r for r in R if r['claude'] and e in r['claude']]; cy=sum(bool(r['claude'][e]) for r in cc)
        ag=[r for r in cc if r['verdict'].get(e) in('yes','no')]
        g=[r['verdict'][e]=='yes' for r in ag]; c=[bool(r['claude'][e]) for r in ag]
        L.append('| %s | %s | %s | %s | %s | %s | %s |'%(e,wil(ys,n),wil(ys2,len(dec)),wil(ys3,len(au)),wil(cy,len(cc)),('%.3f (%d items)'%(sum(x==y for x,y in zip(g,c))/len(g),len(g))) if g else 'n/a',kappa(g,c)))
    L.append('')
open(W+'partB.md','w').write('\n'.join(L)+'\n')
S=['# SUMMARY: independent Gemini audit vs Claude-built numbers\n','Gemini 4 Neon and Gemini 4 Carbon (Vertex, project clinical-infra). Claude-built headline T0 micro-F1 (572 consults): saaras_fill 0.449, mini 0.396, mini_ctc_base 0.398, ft_v2_nohint 0.436.\n','## Part A: scorer re-implemented by Gemini from a written spec (no access to existing scorer code)\n','| engine | Claude | Neon | Neon delta | Carbon | Carbon delta |','|---|---|---|---|---|---|']
CL={'saaras_fill':0.449,'mini':0.396,'mini_ctc_base':0.398,'ft_v2_nohint':0.436}; A={}
for m in ('neon','carbon'):
    try: A[m]=(json.load(open(W+f'partA_{m}.json')).get('result') or {}).get('engines',{})
    except Exception: A[m]={}
for e,c in CL.items():
    row=[e,'%.3f'%c]
    for m in ('neon','carbon'):
        v=A[m].get(e,{}).get('headline'); row+=['n/a','n/a'] if v is None else ['%.4f'%v,'%+.3f'%(v-c)]
    S.append('| '+' | '.join(row)+' |')
S+=['','Detail: partA_neon.md, partA_carbon.md. Gemini normalises free-text names itself, so a delta mixes scoring differences and normaliser differences; large deltas need inspection of the saved scripts.\n','## Part B: audio spot audit\n','MedGemma 2 E4B is a text-only judge (transcripts + labeller heard_as, no audio). See partB.md (recall per engine with 95% Wilson CIs, agreement and kappa with the Claude matcher).\n','## Part C: code review\n','See review_neon.md and review_carbon.md (file:line, severity). No fixes applied.\n']
open(W+'SUMMARY.md','w').write('\n'.join(S)+'\n')
