import sys,os,glob; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
m=sys.argv[1]; model=MODELS[m]
R=os.path.expanduser('~/oc/fable/sttft-v3-20261205/')
files=[R+'train_drive_v3.sh']+sorted(glob.glob(R+'stages/*'))+sorted(glob.glob(R+'scripts/*.py'))+sorted(glob.glob(R+'scripts/*.sh'))
files=[f for f in files if os.path.isfile(f)]
def numbered(f):
    return '=== FILE %s ===\n'%os.path.relpath(f,R)+'\n'.join('%04d|%s'%(i+1,l) for i,l in enumerate(open(f,errors='replace').read().split('\n')))+'\n'
chunks=[];cur='';names=[]
cn=[]
for f in files:
    t=numbered(f)
    if cur and len(cur)+len(t)>220000: chunks.append(cur); cn.append(names); cur='';names=[]
    cur+=t; names.append(os.path.relpath(f,R))
if cur: chunks.append(cur); cn.append(names)
allnames=[os.path.relpath(f,R) for f in files]
Q="""You are reviewing the v0.2 training and evaluation pipeline of a speech-recognition fine-tune (CTC and RNNT models for Indian-English and Indic clinical consult audio, with clinical-term metrics). Find real defects that would: (a) make the trained model worse than it should be, (b) leak held-out/test data into training, tuning or model selection, (c) mis-measure results (wrong metric, wrong denominators, wrong alignment, wrong subset, normalisation asymmetry), or (d) waste GPU time/cost. For EACH finding give: file:line (line numbers are the NNNN| prefixes), severity (critical/high/medium/low), category (worse-model / leak / mis-measure / waste-gpu), the quoted line(s), why it is wrong with a concrete failure scenario, and a suggested fix (do NOT write patches to apply). Rank by severity. Do not pad: report only defects you can justify from the code shown, say 'none found' for a category if so, and flag cross-file issues you cannot confirm because the other file is in another chunk. Do not mention any patient or personal data."""
out=[f'# Code review by {model}: v0.2 training pipeline (sttft-v3-20261205)\n','Read-only review; no fixes applied. Files were sent with line numbers; findings below are verbatim Gemini output per chunk.\n']
for i,c in enumerate(chunks):
    status(f'partC {m} chunk {i+1}/{len(chunks)}')
    p=f"{Q}\n\nThis is chunk {i+1} of {len(chunks)}. Files in this chunk: {cn[i]}. Files in other chunks (not shown): {[n for n in allnames if n not in cn[i]]}.\n\n{c}"
    try: txt=call(model,[{'text':p}],tag=f'C_{m}')
    except Exception as e: txt='CALL FAILED: '+repr(e)
    out.append(f'\n## Chunk {i+1} of {len(chunks)} ({", ".join(cn[i])})\n\n{txt}\n')
open(W+f'/review_{m}.md','w').write('\n'.join(out)); status(f'partC {m} done')
