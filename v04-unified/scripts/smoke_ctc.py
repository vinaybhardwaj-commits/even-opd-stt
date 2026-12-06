import json,os,torch,numpy as np,soundfile as sf,sentencepiece as spm,torchaudio
D=os.path.expanduser('~/oc/fable/unified-v04-20261206'); torch.set_num_threads(4)
sp=spm.SentencePieceProcessor(model_file=D+'/data/latin_spm.model'); NATIVE=256  # stand-in for the native 256+blank CTC head; real run reads it from the .nemo
rows=[json.loads(l) for l in open(D+'/data/train.jsonl')][:8]
def ids(t):  # latin runs -> extended pieces (offset after native vocab); native chars -> hashed stand-in ids
    import re; o=[]
    for tok in re.split(r'(\s+)',t):
        if re.fullmatch(r'[A-Za-z][A-Za-z0-9\']*',tok): o+= [NATIVE+1+i for i in sp.encode(tok)]
        elif tok.strip(): o+=[1+ord(c)%NATIVE for c in tok]
    return o
tgt=[torch.tensor(ids(w['text'])) for w in rows]; V=NATIVE+1+sp.get_piece_size()
mel=torchaudio.transforms.MelSpectrogram(16000,n_mels=64)
def feat(w):
    x,sr=sf.read(w['parts'][0]['path'],dtype='float32'); x=x if x.ndim==1 else x.mean(1); return mel(torch.from_numpy(x[:16000*20])).log1p().T
F=[feat(w) for w in rows]
net=torch.nn.Sequential(torch.nn.Linear(64,256),torch.nn.GELU(),torch.nn.Linear(256,V)); ctc=torch.nn.CTCLoss(blank=0,zero_infinity=True); opt=torch.optim.Adam(net.parameters(),lr=2e-3); L=[]
for s in range(40):
    tot=0
    for f,t in zip(F,tgt):
        lp=net(f).log_softmax(-1).unsqueeze(1); tot=tot+ctc(lp,t.unsqueeze(0),torch.tensor([lp.shape[0]]),torch.tensor([len(t)]))
    tot=tot/len(F); tot.backward(); opt.step(); opt.zero_grad(); L.append(tot.item())
print('VOCAB native+latin',V,'LOSS',[round(x,1) for x in L[::8]]); assert L[-1]<L[0]*0.9; print('SMOKE_CTC_OK (head-extension + CTC loss only; real 600M NeMo load is UNVERIFIED on CPU)')
