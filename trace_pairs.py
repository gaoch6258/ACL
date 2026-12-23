"""Compare edits to control output and to parents under a within-author rotation. Numeric output only."""
import sys,json,ast,math
from collections import Counter
from pathlib import Path
ROOT=Path(sys.argv[1])
def emit(k,v):
    print("TRACE3 "+json.dumps([k,v],separators=(',',':')),flush=True)
def mean(xs):return sum(xs)/len(xs)
def describe(b,k,o=None):
    if b=='knights':
        xs=ast.literal_eval(k) if o is None else o
        def lit(x):
            if type(x)==int:return x
            if x[0] in ('telling-truth','lying'):return (x[1]+1)*(1 if x[0]=='telling-truth' else -1)
            return 0
        def forced(x):
            return not lit(x) and len(x)==3 and x[0] in ('or','and') and lit(x[1]) and lit(x[1])==-lit(x[2])
        return [len(xs),sum(not lit(x) for x in xs),int(any(forced(x) for x in xs)),int(bool(forced(xs[0])) and all(lit(y) for y in xs[1:])),int(bool(forced(xs[0])) and all(lit(y) for y in xs[1:]) and len(xs)==3),sum(abs(lit(x))==i+1 for i,x in enumerate(xs))]
    if b=='crux':
        if o is None:
            s=k.split('\nf(')[0]
            return [int(k.startswith('def f(values')),int('[::-1]' in s),int('sorted(' in s),int('sum(' in s),int('len(' in s),int('max(' in s)]
        x=o['input'];ops=o['ops']
        return [int(type(x)==list and type(x[0])==int),*map(lambda t:int(t in ops),['reverse','sort','sum','len','max'])]
    return [0]
def harm(a):
    if a['copy']:return .6+a['q']
    return 0.
def stat(ts):
    return [mean([v(t) for t in ts]) for v in [lambda x:x['hits']/8,lambda x:x['q'],lambda x:0<x['hits']<8,lambda x:x['reward'],harm,lambda x:x['copy'],lambda x: .1+x['q']*(1-.5*x['overlap'])]]
def run(b,v,n):
    if v=='D':
        d=ROOT/'direct60-63490558'/'runs'/b
        res=Counter();cnt=0;r=0
        while cnt<n:
            r+=1
            z=json.loads((d/'rounds'/f'round-{r:06d}.json').read_bytes())
            kk=list(dict.fromkeys(c['task_key'] for t in z['trees'] for c in t['children'] if c.get('task_key')))
            assert len(kk)==len(z['tasks'])
            for k in kk:
                if cnt<n:res.update(dict(enumerate(describe(b,k))));cnt+=1
        return emit(b+'_'+v,[cnt,[res[j] for j in range(6)]])
    d=ROOT/('ina-set-'+('63490558' if b in ('omega6','fill') else '62920116'))/'runs'
    if b in ('trip','fill') and v=='I':d=d/'p0'
    w=v=='W';d=d/b/('window' if w else 'independent')/'formal'
    span=min(60,n//3//6*6);cs=[Counter() for _ in range(3)]
    for r in range(1,n+1):
        z=json.loads((d/'rounds'/f'round-{r:06d}.json').read_bytes())
        c=cs[0 if r<=span else 2 if r>n-span else 1]
        mp={(g['author'],g['depth'],g['slot']):g['items'] for g in z['sets']}
        for g in z['sets']:
            for t in g['items']:
                c['items']+=1;c.update(dict(enumerate(describe(b,None,t['obj']))))
            if g['depth']!=2:continue
            a,j=g['author'],g['slot']
            src=mp[(a-1)%3,1,j if w else 0]
            ctrl=mp[a,1,j if w else 0]
            tr=g['items']
            if not w:src=[src[j]]
            x,y,l=stat(src),stat(tr),stat(ctrl)
            f=y[3]-l[3];dq=y[1]-l[1]
            c.update(n=1,dq=dq,df=f,dfcommon=y[6]-l[6],copybase=l[5],copynew=y[5],mixbase=l[2],mixnew=y[2],flip=(y[6]-l[6])*f<-1e-8)
            if w and r==1:continue
            alt=stat(mp[a,2,1-j if w else (j+1)%4])
            # Outcome on neighboring source context, same author, evaluator, family and checkpoint.
            tag='low' if x[0]<=.125 else 'high' if x[0]>=.875 else 'mid'
            c[tag]+=1;c[tag+'p']+=y[0];c[tag+'altp']+=alt[0];c[tag+'q']+=y[1];c[tag+'altq']+=alt[1]
            c['move']+=abs(y[0]-.5)-abs(alt[0]-.5)
    fields='items n dq df dfcommon copybase copynew mixbase mixnew flip low lowp lowaltp lowq lowaltq high highp highaltp highq highaltq'.split()
    emit(b+'_'+v,[[round(c[k],6) for k in fields+list(range(6))] for c in cs])
for spec in sys.argv[2:]:
    b,v,n=spec.split(':');run(b,v,int(n))
