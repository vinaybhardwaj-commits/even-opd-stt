import json,os,collections
from transformers import WhisperTokenizerFast
T=WhisperTokenizerFast.from_pretrained('/home/eta/.cache/huggingface/hub/models--openai--whisper-large-v3/snapshots/06f233fe06e710322aca913c1bc4249a0d71fce1')
R='/home/eta/oc/fable/v05-20261206/recipe/out/modal/'
D={'A':R+'eval_v05A_best/ft_tx/','B':R+'eval_v05Beval_best/ft_tx/','J2':'/home/eta/oc/fable/unified-v04-20261206/out/modal/ft_tx/v04_whisper/'}
W=json.load(open('s2_win.json')); idx={(w['u'],w['i']):w for w in W}
cache={}
for k,d in D.items():
    for f in os.listdir(D['B']):
        for i,s in enumerate(json.load(open(d+f))['segments']):
            idx[(f[:-5],i)][k+'tok']=len(T(s['text'],add_special_tokens=False)['input_ids'])
json.dump(W,open('s2_win.json','w'))
