import json,os,sys,torch,numpy as np,soundfile as sf
from transformers import WhisperForConditionalGeneration,WhisperProcessor
D=os.path.expanduser('~/oc/fable/unified-v04-20261206'); torch.set_num_threads(4)
P=WhisperProcessor.from_pretrained('openai/whisper-tiny'); M=WhisperForConditionalGeneration.from_pretrained('openai/whisper-tiny')
rows=[json.loads(l) for l in open(D+'/data/train.jsonl') if '"lang": "kn"' in l or '"lang": "hi"' in l][:4]+[json.loads(l) for l in open(D+'/data/train.jsonl') if '"lang": "en"' in l][:4]
def audio(w):
    a=[]; 
    for p in w['parts']:
        x,sr=sf.read(p['path'],dtype='float32'); x=x if x.ndim==1 else x.mean(1); a.append(x)
    return np.concatenate(a)[:16000*30]
feats=P.feature_extractor([audio(w) for w in rows],sampling_rate=16000,return_tensors='pt').input_features
P.tokenizer.set_prefix_tokens(language=None,task='transcribe')  # no language token: model learns code-switching
lab=P.tokenizer([w['text'] for w in rows],padding=True,return_tensors='pt'); y=lab.input_ids.masked_fill(lab.attention_mask==0,-100)
opt=torch.optim.AdamW(M.parameters(),lr=1e-4); L=[]
for s in range(25):
    out=M(input_features=feats,labels=y); out.loss.backward(); opt.step(); opt.zero_grad(); L.append(out.loss.item())
print('LOSSES',[round(x,2) for x in L[::4]]); assert L[-1]<L[0]-0.3,'loss did not fall'; print('SMOKE_WHISPER_OK')
