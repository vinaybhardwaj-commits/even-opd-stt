import json,os,re,sys,collections,statistics as st
R='/home/eta/oc/fable/v05-20261206/recipe/out/modal/'
B=R+'eval_v05Beval_best/ft_tx/'; A=R+'eval_v05A_best/ft_tx/'
import csv
H={r['consult_uid']:r for r in csv.DictReader(open('/home/eta/oc/fable/v05-20261206/recipe/data/heldout600.tsv'),delimiter='\t')} if os.path.exists('/home/eta/oc/fable/v05-20261206/recipe/data/heldout600.tsv') else {}
def loopchars(t):
    # chars in repeated n-gram loops: word n-gram (n=1..6) repeated >=3 consecutive times
    w=t.split(); n_loop=0; i=0; mark=[0]*len(w)
    for n in range(1,7):
        i=0
        while i+n<=len(w):
            g=w[i:i+n]; k=1
            while w[i+k*n:i+(k+1)*n]==g: k+=1
            if k>=3:
                for j in range(i+n, i+k*n): mark[j]=1   # extra copies beyond first
                i+=k*n
            else: i+=1
    return sum(len(w[j])+1 for j in range(len(w)) if mark[j])
def script(t):
    c=collections.Counter()
    for ch in t:
        o=ord(ch)
        if 0x900<=o<0x980: c['deva']+=1
        elif 0xC80<=o<0xD00: c['knda']+=1
        elif 0xC00<=o<0xC80: c['telu']+=1
        elif ch.isascii() and ch.isalpha(): c['latn']+=1
    return c
rows=[]
for f in sorted(os.listdir(B)):
    u=f[:-5]; b=json.load(open(B+f))['segments']; a=json.load(open(A+f))['segments']
    r=dict(u=u,lang=H.get(u,{}).get('lang','?'),nseg=len(b),dur=b[-1]['end'] if b else 0)
    for tag,s in (('A',a),('B',b)):
        t=' '.join(x['text'] for x in s); r[tag+'len']=len(t); r[tag+'loop']=sum(loopchars(x['text']) for x in s)
        r[tag+'segchars']=[len(x['text']) for x in s]; r[tag+'empty']=sum(1 for x in s if not x['text'].strip())
        r[tag+'scr']=script(t)
    rows.append(r)
json.dump(rows,open('s1_rows.json','w'))
TA=sum(r['Alen'] for r in rows); TB=sum(r['Blen'] for r in rows)
LA=sum(r['Aloop'] for r in rows); LB=sum(r['Bloop'] for r in rows)
print('consults',len(rows),'chars A %d B %d diff %+d (%.1f%%)'%(TA,TB,TB-TA,100*(TB-TA)/TA))
print('loop chars A %d B %d diff %+d  -> loops explain %.1f%% of extra'%(LA,LB,LB-LA,100*(LB-LA)/(TB-TA)))
# per-segment distribution
sa=[c for r in rows for c in r['Asegchars']]; sb=[c for r in rows for c in r['Bsegchars']]
print('segments',len(sa),len(sb))
for q in (50,75,90,95,99):
    print('seg chars p%d A %d B %d'%(q,sorted(sa)[len(sa)*q//100],sorted(sb)[len(sb)*q//100]))
print('empty segs A %d B %d'%(sum(r['Aempty'] for r in rows),sum(r['Bempty'] for r in rows)))
# where is extra: bucket per segment diff
d=[cb-ca for r in rows for ca,cb in zip(r['Asegchars'],r['Bsegchars'])]
print('seg diff sum',sum(d),'pos sum',sum(x for x in d if x>0),'neg',sum(x for x in d if x<0))
for lo,hi in ((-9999,-100),(-100,-20),(-20,20),(20,100),(100,200),(200,9999)):
    sel=[x for x in d if lo<=x<hi]; print('  segdiff [%d,%d): n=%d sum=%+d'%(lo,hi,len(sel),sum(sel)))
# segs at cap: 220 tokens -> near-max length
by=collections.defaultdict(lambda:[0,0,0,0])
for r in rows:
    l=r['lang']; by[l][0]+=1; by[l][1]+=r['Alen']; by[l][2]+=r['Blen']; by[l][3]+=r['Bloop']-r['Aloop']
for l,v in sorted(by.items(),key=lambda x:-x[1][0]): print('lang',l,'n',v[0],'A',v[1],'B',v[2],'ratio %.3f'%(v[2]/max(1,v[1])),'loopdiff',v[3])
sA=collections.Counter();sB=collections.Counter()
for r in rows: sA.update(r['Ascr']); sB.update(r['Bscr'])
print('script chars A',dict(sA)); print('script chars B',dict(sB))
