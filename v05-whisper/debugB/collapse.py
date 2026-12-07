"""collapse word n-gram loops (n=1..8, >=3 consecutive copies) to MAXK copies; per segment. usage: collapse.py SRC_TXDIR DST_TXDIR [MAXK=2]"""
import json,os,sys
def collapse(t,maxk=2):
    w=t.split()
    for n in range(1,9):
        out=[];i=0
        while i<len(w):
            g=w[i:i+n];k=1
            while len(g)==n and w[i+k*n:i+(k+1)*n]==g: k+=1
            if k>=3: out+=g*maxk; i+=k*n
            else: out.append(w[i]); i+=1
        w=out
    return ' '.join(w)
if __name__=='__main__':
    s,d=sys.argv[1:3]; mk=int(sys.argv[3]) if len(sys.argv)>3 else 2; os.makedirs(d,exist_ok=True)
    for f in os.listdir(s):
        if not f.endswith('.json'): continue
        j=json.load(open(os.path.join(s,f)))
        for seg in j['segments']: seg['text']=collapse(seg['text'],mk)
        json.dump(j,open(os.path.join(d,f),'w'),ensure_ascii=False)
