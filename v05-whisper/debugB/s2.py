import json,os,numpy as np,soundfile as sf,collections,re,csv
src=open('s1.py').read(); ns={}; exec(src.split('rows=[]')[0],ns); loopchars=ns['loopchars']
R='/home/eta/oc/fable/v05-20261206/recipe/out/modal/'
D={'A':R+'eval_v05A_best/ft_tx/','B':R+'eval_v05Beval_best/ft_tx/','J2':'/home/eta/oc/fable/unified-v04-20261206/out/modal/ft_tx/v04_whisper/'}
AU='/home/eta/oc/fable/unified-v04-20261206/data/heldout_audio/'
H={r['consult_uid']:r for r in csv.DictReader(open('/home/eta/oc/fable/unified-v04-20261206/data/heldout600.tsv'),delimiter='\t')}
out=[]
for f in sorted(os.listdir(D['B'])):
    u=f[:-5]; x,sr=sf.read(AU+u+'.flac',dtype='float32'); x=x if x.ndim==1 else x.mean(1)
    if sr!=16000:
        import scipy.signal as ss; x=ss.resample_poly(x,16000,sr).astype('float32'); sr=16000
    seg={k:json.load(open(d+f))['segments'] for k,d in D.items()}
    for i in range(len(seg['B'])):
        c=x[i*480000:(i+1)*480000]
        # speech-activity proxy: frac of 30ms frames with rms > -40 dBFS and > (median+10dB)
        fr=c[:len(c)//480*480].reshape(-1,480); rms=20*np.log10(np.sqrt((fr**2).mean(1))+1e-9)
        act=float(np.mean(rms>max(-45,np.median(rms)+10))) if len(rms) else 0
        rec=dict(u=u,i=i,lang=H[u]['lang'],dur=len(c)/16000,db=float(np.percentile(rms,95)) if len(rms) else -99,act=act)
        for k in D: t=seg[k][i]['text']; rec[k]=len(t); rec[k+'L']=loopchars(t); rec[k+'bang']='city of Bangalore' in t
        out.append(rec)
json.dump(out,open('s2_win.json','w'))
print(len(out))
