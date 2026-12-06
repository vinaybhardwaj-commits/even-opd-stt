"""CPU unit test for the v0.4 unified head (run: python -B scripts/test_unified_head.py). Prints TEST_UNIFIED_HEAD_OK.
1. routing/host checks on the real language_masks.json + real vocab.json tokenizer (if the HF snapshot is present locally)
2. train_conformer.py --tiny --lang_check on synthetic audio: one batch per language (en kn hi te ta ml) + code-mixed rows, forward + CTC loss + backward/steps."""
import os,sys,json,subprocess,tempfile,re
import numpy as np,soundfile as sf,torch,sentencepiece as spm
S=os.path.dirname(os.path.abspath(__file__)); D=os.path.dirname(S); sys.path.insert(0,S); import unified_head as UH
SP=spm.SentencePieceProcessor(model_file=D+'/data/latin_spm.model')
TEXT={'en':'sugar 200 BP normal take tablet twice daily','kn':'ಹೌದು ಸರಿ ಮತ್ತೆ ಬನ್ನಿ','hi':'हाँ ठीक है दवाई लीजिए','te':'అవును సరే మళ్ళీ రండి',
      'ta':'ஆமாம் சரி மீண்டும் வாருங்கள்','ml':'അതെ ശരി വീണ്ടും വരൂ'}
MIXED=[('kn','ಸಕ್ಕರೆ 200 ಇದೆ sugar test ಮಾಡಿ'),('hi','BP 140 है tablet 2 बार लीजिए'),('te','B12 test చేయండి 4th day'),('en','okay ठीक है tablet 10 mg')]
# ---- 1. host + routing on the real assets
mj=UH.local_masks_json(); NS=UH.NativeSlices.from_json(mj) if mj else UH.NativeSlices.synthetic()
L=NS.langs; print('slices from',mj or 'synthetic',sorted(L))
assert UH.host_lang('en',TEXT['en'],L)=='hi' and UH.host_lang('en','okay ठीक है',L)=='hi' and UH.host_lang('en','okay ಸರಿ',L)=='kn'
for l in ('kn','hi','te','ta','ml'): assert UH.host_lang(l,TEXT[l],L)==l
for w in ('sugar','B12','10','4th',"o'clock"): assert UH.is_latin(w),w
lg=torch.randn(2,7,5633)
try: NS.native_lp(lg,['en','hi']); raise SystemExit('expected assertion for unresolved en host')
except AssertionError: pass
assert NS.native_lp(lg,[UH.host_lang('en',TEXT['en'],L),'kn']).shape==(2,7,257)
if mj:
    sys.path.insert(0,os.path.expanduser('~/oc/fable/sttft-v3-20261205/scripts')); from tok import Tok   # read-only import of the v3 tokenizer
    ids=UH.encode(TEXT['en'],Tok('hi'),SP); assert ids and all(i>=UH.LAT_OFF for i in ids),ids        # pure English -> Latin head only, numerals included
    for l,t in MIXED:
        h=UH.host_lang(l,t,L); ids=UH.encode(t,Tok(h),SP)
        assert any(i>=UH.LAT_OFF for i in ids) and any(i<UH.BLANK for i in ids) and 0 not in ids and UH.BLANK not in ids,(l,ids)   # both heads used, no <unk>, no blank in targets
        assert max(ids)<UH.LAT_OFF+SP.get_piece_size()
    print('routing OK (real vocab.json tokenizer)')
# ---- 2. tiny end-to-end
T=tempfile.mkdtemp(prefix='v04_head_test_'); rng=np.random.default_rng(0); R=[]
def row(i,l,t):
    p='%s/a%02d.flac'%(T,i); sf.write(p,(rng.standard_normal(40000)*0.05).astype('float32'),16000)
    return {'id':'t%02d'%i,'uid':'u%02d'%i,'lang':l,'dur':2.5,'text':t,'parts':[{'path':p,'t0':0.0,'t1':2.5}]}
for l,t in TEXT.items(): R.append(row(len(R),l,t))
for l,t in MIXED: R.append(row(len(R),l,t))
for n in ('train','dev'): open('%s/%s.jsonl'%(T,n),'w').write('\n'.join(json.dumps(r,ensure_ascii=False) for r in R)+'\n')
cmd=[sys.executable,'-B',S+'/train_conformer.py','--tiny','--lang_check','--work',T+'/work','--train',T+'/train.jsonl','--dev',T+'/dev.jsonl','--spm',D+'/data/latin_spm.model',
     '--epochs','1','--accum','1','--max_sec','1','--dev_n','50','--lr','1e-3']          # max_sec 1 < dur 2.5 -> every batch is a single row (one batch per language/mixed row)
p=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='')); out=p.stdout+p.stderr; print(out[-3000:])
assert p.returncode==0,'train_conformer --tiny failed rc=%d'%p.returncode
for g in list(TEXT)+['code-mixed']: assert re.search(r'LANGCHECK %s n=\d+ .*loss [0-9.]+'%re.escape(g),out),'missing LANGCHECK '+g
assert 'LANGCHECK OK' in out and 'TRAIN_DONE' in out
steps=re.findall(r'step (\d+)/(\d+) loss ([0-9.na]+)',out); assert steps and all(s[2]!='nan' for s in steps),steps
assert int(re.search(r'TRAIN_DONE step (\d+)',out).group(1))==len(R),'expected one step per batch'
print('TEST_UNIFIED_HEAD_OK %d batches (%s + %d code-mixed), workdir %s'%(len(R),' '.join(TEXT),len(MIXED),T))
