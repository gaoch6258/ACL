"""Compare actually solved groups at matched budgets. Only structural counts leave the machine."""
import ast,re,sys,json,math,itertools
from collections import Counter,defaultdict
from pathlib import Path
from trace_ina import feat,tree,freeze,emit,avg
BENCH=['knights','erdos','crux','omega6','trip','fill']
MATH=['gcd','factors','det','rank','linear2','polygon']
def omega(key):
    f,data=key.split(':',1)
    if f=='gcd':
        x,y=sorted(map(int,data.split(':')),reverse=True);n=0
        while y:n+=1;x,y=y,x%y
    elif f=='factors':
        x=int(data);k=2;n=0
        while k*k<=x:
            while x%k==0:x//=k;n+=1
            k+=1 if k==2 else 2
        n+=int(x>1)
    elif f=='polygon':n=len(data.split(':')[1])
    else:
        m=json.loads(data);n=len(m[0]) if f=='linear2' else len(m)
    return MATH.index(f),n
def logical(x):
    if isinstance(x,int):return (0,int(x<0),0)
    if x[0] in ('telling-truth','lying'):return (0,int(x[0]=='lying'),0)
    a=[logical(y) for y in x[1:]]
    return 1+sum(t[0] for t in a),sum(t[1] for t in a),1+max(t[2] for t in a)
def attributes(b,k,t=None,mode=None):
    if b=='crux':
        if t is None:
            ty=['values','words','text','table'].index(k[6:].split(')')[0].split(',')[0])
            n=len(re.findall(r'^    [a-h] = ',k,re.M));assert n>0
            return 0,n,ty,int(n==1)
        n,one,il,ty=feat(b,t)
        return ['code_o','code_i','code_f'].index(mode),n,ty,one
    if b=='knights':
        arr=ast.literal_eval(k) if t is None else t
        a=list(map(logical,arr));n=len(arr)
        return n,n,sum(x[0] for x in a),int(any(x[2]>1 for x in a))
    if b=='erdos':
        if t is None:
            n=int(k.split('through ')[1].split('.')[0])+1
            m=k.count('(')
            ty=0 if 'diameter' in k else 1 if 'triangle' in k else 2
        else:
            n,m,tr,di=feat(b,t);ty=0 if di else 1 if tr else 2
        return ty,n,m,int(n<=8)
    if b=='omega6':
        f,n=omega(k) if t is None else (MATH.index(t[0]),feat(b,t)[0])
        return f,n,0,int(n<=2)
    if b=='trip':
        n,anchor,extra,small=feat(b,t)
        return n,n,extra,small
    if b=='fill':
        n,chars,concat,ga=feat(b,t)
        kind=next((i for i,s in enumerate(['Concat','GetAll','GetToken','SubStr','ToCase','Trim','GetFirst']) if s in t[0]),7)
        return kind,n,chars,concat

def flatten(t):
    if t.get('task_key') is not None:yield t
    for v in t.get('children',[]):yield from flatten(v)

class Bank:
    def __init__(self):
        self.c=Counter();self.ids=Counter();self.groups=defaultdict(Counter);self.history=set()
    def add(self,key,h,tr,attr,aux,used):
        g,n,m,f=attr
        if key in self.history:isnew=0
        else:self.history.add(key);isnew=1
        self.ids[key]+=1
        mix=0<h<8
        row=dict(n=1,new=isnew,mix=mix,zero=h==0,full=h==8,hits=h,q=h*(8-h)/16,cut=tr,size=n,second=m,flag=f,newmix=mix*isnew,probe=aux,used=used)
        self.c.update(row);self.groups[g].update(row)
    def report(self):
        def vals(d):return [d[k] for k in 'n new mix zero full hits q cut size second flag newmix probe used'.split()]
        return [vals(self.c),{i:vals(v) for i,v in self.groups.items()},sum(sorted(self.ids.values())[-5:])]

def run(d,b,ver,target):
    keys=set();allbank=Bank();new=Bank();roots=Bank();tail=Bank();extra=Counter();profile=Counter();chunk=Counter()
    n=0;r=0
    while n<target:
        r+=1
        z=json.loads((d/'rounds'/f'round-{r:06d}.json').read_bytes())
        seq=[]
        if ver=='D':
            leaves=[l for t in z['trees'] for l in flatten(t)]
            bykey={}
            for l in leaves:bykey.setdefault(l['task_key'],[]).append(l)
            assert len(bykey)==len(z['tasks'])
            extra.update(invalid=z['invalid'],proposed=z['proposals'],leaves=len(leaves))
            for key,x in zip(bykey,z['tasks']):
                assert key[:300]==x['key'] and x['n']==8
                attr=attributes(b,key)
                seq.append((key,x['hits'],x['truncated'],attr,x.get('p_direct',0),int(x['value']>0),False))
        else:
            mode=z['mode'];extra.update(invalid=z['invalid'],proposed=z['proposals'])
            for g in z['sets']:
                for x in g['items']:
                    obj=x['obj'];a=attributes(b,None,obj,mode)
                    seq.append((x['key'],x['hits'],x['truncated'],a,0,0,False))
            for row in z['roots']:
                for x in row:
                    a=attributes(b,None,x['obj'],mode)
                    seq.append((x['key'],x['hits'],0,a,0,0,True))
        assert n+len(seq)==z['questions']
        for key,h,tr,a,v,u,root in seq:
            if n>=target:break
            n+=1
            allbank.add(key,h,tr,a,v,u)
            (roots if root else new).add(key,h,tr,a,v,u)
            if n>target-432:tail.add(key,h,tr,a,v,u)
            if b=='crux':profile[a[2]]+=1
        if n>=target:break
    emit(b+'_'+ver,[target,r,allbank.report(),new.report(),roots.report(),extra,profile,tail.report()])
if __name__=='__main__':
    root=Path(sys.argv[1])
    for a in sys.argv[2:]:
        b,v,n=a.split(':')
        if v=='D':d=root/'direct60-63490558'/'runs'/b
        else:
            d=root/('ina-set-'+('63490558' if b in ['omega6','fill'] else '62920116'))/'runs'
            if b in ['trip','fill'] and v=='I':d=d/'p0'
            d=d/b/('independent' if v=='I' else 'window')/'formal'
        run(d,b,v,int(n))
