"""CPU-only replay of completed INA rounds. Emit sufficient statistics, never examples or question keys."""
import sys,json,math,statistics,hashlib,re
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache

def avg(a):
    return sum(a)/len(a) if len(a) else 0

def tidy(x):
    if isinstance(x,float):return round(x,6)
    if isinstance(x,(list,tuple)):return [tidy(t) for t in x]
    if isinstance(x,dict):return {k:tidy(v) for k,v in x.items()}
    return x

def emit(k,v):
    print("TRACE3 "+json.dumps([k,tidy(v)],separators=(',',':'),allow_nan=False),flush=True)

def freeze(o):return json.dumps(o,sort_keys=True,separators=(',',':'))
def norm(v):
    m=avg(v)
    s=math.sqrt(sum((x-m)**2 for x in v)/(len(v)-1))
    return [(x-m)/(s+1e-4) if s>1e-9 else 0 for x in v]

def tree(t):
    if isinstance(t,int):return (0,int(t<0),0)
    if t[0] in ('telling-truth','lying'):return (0,int(t[0]=='lying'),0)
    z=[tree(y) for y in t[1:]]
    return (1+sum(y[0] for y in z),sum(y[1] for y in z),1+max(y[2] for y in z))

def feat(b,o):
    if b=='knights':
        a=[tree(x) for x in o]
        return len(o),sum(x[0] for x in a),max(x[2] for x in a),int(any(x[2]>1 for x in a))
    if b=='crux':
        x=o['input']
        typ=(0 if type(x[0])==int else 1) if isinstance(x,list) else 2 if isinstance(x,str) else 3
        return len(o['ops']),int(len(o['ops'])==1),int(typ==0),typ
    if b=='erdos':
        q=o['query'];n=o['n']
        return n,len(o['edges']),int(q=='triangles'),int(q=='diameter')
    if b=='trip':
        return len(o[0]),len(o[2]),len(o[3]),int(len(o[0])==3)
    if b=='fill':
        s=o[0]
        return len(s),sum(map(len,o[1]))/4,int('Concat' in s),int('GetAll' in s)
    f,x=o
    if isinstance(x,dict):x=[x['coefficients'],x['solution']]
    return len(x[1]) if f in ('gcd','polygon') else len(x[0]) if f=='linear2' else len(x),0,0,0

def shape(b,o):
    if b=='crux':return (feat(b,o)[3],tuple(o['ops']))
    if b=='knights':
        def small(x):return ('+' if x>0 else '-') if type(x)==int else (x[0],small(x[1]),small(x[2]))
        return tuple(small(x) for x in o)
    if b=='erdos':return (tuple(feat(b,o)),tuple(sorted(Counter(v for e in o['edges'] for v in e).values())))
    if b=='fill':return o[0]
    if b=='trip':return (len(o[0]),len(o[2]),len(o[3]),tuple(sorted(o[1])))
    f,x=o
    if isinstance(x,dict):x=[x['coefficients'],x['solution']]
    if f=='gcd':return (f,tuple(x[1]))
    if f=='polygon':return (f,x[0],len(x[1]))
    if f=='factors':return (f,tuple(sorted(Counter(x).values())))
    m=x[0] if f=='linear2' else x
    return (f,tuple(tuple(int(z!=0) for z in v) for v in m))

def summary(rows):
    a=Counter()
    for x in rows:a.update(x)
    return a

def agg(rows):
    c=summary(rows)
    return [c[k] for k in 'n bad copy dupe zero full mix good hits q trunc old within fresh sz aux big flag shape late refhit solveNZ proposeNZ updates mixedAll solverN g8repeat usePos badPos invalidFlip posCopy copyFlip mixedRetry'.split()]

def reward(rows):
    c=summary(rows)
    return [c[k] for k in 'cases pos neg fsum fabs fsq dq dcopy purecopy qopp qflat qabs raw absL absF absBad absAll flips zeroGain oppose changes up down posAfter posF newWin oldWin rawchange childQ baseQ srcmix srcbad badpos goodpos locBadpos locGoodpos groupN rankChanged baseBad childBad earlyreward lateReward'.split()]

def tasks(xs):
    a=Counter();ids=Counter();sh=Counter()
    for key,sk,h,tr,v in xs:
        ids[key]+=1;sh[sk]+=1
        a.update(n=1,mix=0<h<8,zero=h==0,full=h==8,h=h,tr=tr,sz=v[0],aux=v[1],big=v[2],flag=v[3])
    return [a[k] for k in 'n mix zero full h tr sz aux big flag'.split()]+[len(ids),len(sh),sum(sorted(ids.values())[-5:]),sum(sorted(sh.values())[-5:])]

def audit(path,N):
    d=Path(path);b=d.parents[1].name;w=d.parent.name=='window';name=b+('_W' if w else '_I')
    E=1e-8
    rr=[];previous=set();psh=set();future=[];allx=[];types=defaultdict(list)
    inherited=Counter();lastpool=None;ind=Counter()
    for r in range(1,N+1):
        z=json.loads((d/'rounds'/f'round-{r:06}.json').read_bytes())
        assert z['round']==r and z['questions']==(27*(2*r-1) if w else 60*r)
        groups=z['sets'];mp={(g['author'],g['depth'],g['slot']):g['items'] for g in groups}
        nset=Counter((g['author'],g['depth']) for g in groups)
        mode=z['mode'];u=z['ranks'][0]['updates']
        c=Counter(bad=z['invalid'],shape=z['shapes'],solveNZ=sum(t['roles'].get('answer',0)>0 for t in u),proposeNZ=sum(t['roles'].get('problem',0)>0 for t in u),updates=len(u),mixedAll=z['mixed'],solverN=z['unique'],g8repeat=z['unique']-z['distinct'])
        ind.update(z.get('induction',{}))
        keys=set();shapes=set();fs=iter(z['future']);pool=defaultdict(list)
        if w and lastpool:
            assert z['roots'] and [x['obj'] for x in z['roots'][0]]==prevfront
            for j,a in enumerate(z['roots'][0]):
                vv=lastpool[freeze(a['obj'])]
                assert vv
                hh=[z['roots'][i][j]['hits'] for i in range(3)]
                inherited.update(n=1,unambiguous=len(vv)==1,mix=sum(0<h<8 for h in hh),zero=hh.count(0),full=hh.count(8))
                if len(vv)==1 and b not in ('crux','omega6'):
                    f,who,h=vv[0]
                    if abs(f)>E:
                        g='p' if f>0 else 'm'
                        other=[h2 for i,h2 in enumerate(hh) if i!=who]
                        inherited.update({g:1,g+'Old':h*(8-h)/16,g+'New':avg([h2*(8-h2)/16 for h2 in other])})
        for g in groups:
            a,dep,j=g['author'],g['depth'],g['slot'];m=g['invalid'];ts=g['items']
            val=[x['reward'] for x in ts];lv=norm(val+[-1.]*m);no=norm(val)
            wt=.25/((4+m)*nset[a,dep])
            c.update(absL=wt*sum(map(abs,lv)),absBad=wt*sum(map(abs,lv[4:])))
            if dep==1:
                c.update(groupN=1)
                av=[x['adv'] for x in ts]
                c.update(rankChanged=any((av[k]-av[l])*(lv[k]-lv[l])<-E for k in range(4) for l in range(k)))
            refs={freeze(t['obj']) for t in g['refs']}
            prev=(z['roots'][a][j:j+1] if w else []) if dep==1 else mp[(a-1)%3,1,j if w else 0]
            if dep==2 and not w:prev=[prev[j]]
            assert [x['key'] for x in prev]==g['prior']
            if dep==2 and (not w or r>1):
                alt=mp[(a-1)%3,1,1-j if w else 0]
                if not w:alt=[alt[(j+1)%4]]
                def match(t,ps):return avg([int(shape(b,t['obj'])==shape(b,y['obj'])) for y in ps])
                for t in ts:
                    inherited.update(edges=1,actual=match(t,prev),shuffled=match(t,alt),same=int(any(x['key']==t['key'] for x in prev)),delta=t['q']-avg([y['q'] for y in prev]))
            for k,t in enumerate(ts):
                h=t['hits'];mix=0<h<8;q=h*(8-h)/16;cp=t['copy'];adv=t['adv'];late=t['attempt']>=3
                assert abs(q-t['q'])<1e-7
                f=0
                if dep==1:
                    nxt=(a+1)%3;ctrl=mp[nxt,1,j];tr=mp[nxt,2,j if w else k]
                    assert all(x['solver']==(a+2)%3 for x in ctrl+tr)
                    def mean(z,k):return avg([x[k] for x in z])
                    def cost(v):return avg([(0.6+x['q'])*x['copy'] for x in v])
                    f=mean(tr,'reward')-mean(ctrl,'reward')
                    assert abs(f-next(fs))<1e-6
                    if not w or k==0:
                        dq=mean(tr,'q')-mean(ctrl,'q');dc=cost(ctrl)-cost(tr)
                        future.append(f)
                        c.update(cases=1,pos=f>E,neg=f<-E,fsum=f,fabs=abs(f),fsq=f*f,dq=dq,dcopy=dc,purecopy=abs(f)>E and abs(f-dc)<E,qopp=f*dq<-E,qflat=abs(f)>E and abs(dq)<E,qabs=abs(dq),childQ=mean(tr,'q'),baseQ=mean(ctrl,'q'),baseBad=mean(ctrl,'copy'),childBad=mean(tr,'copy'))
                        if w:
                            for x in tr:pool[freeze(x['obj'])].append((f,x['solver'],x['hits']))
                    c.update(raw=1,absF=wt*abs(f),flips=lv[k]*adv<-E,zeroGain=abs(lv[k])<E and abs(adv)>E,oppose=lv[k]*f<-E,changes=(lv[k]>E)!=(adv>E),up=lv[k]<=E and adv>E,down=lv[k]>E and adv<=E,posAfter=adv>E,posF=f>E,srcmix=mix,srcbad=cp)
                assert abs(adv-lv[k]-f)<1e-6
                obj=t['obj'];sk=shape(b,obj);key=(mode,t['key']);fmt=feat(b,obj)
                rec=(key,sk,h,t['truncated'],fmt)
                allx.append(rec);types[mode].append(rec)
                pos=max(adv,0)*wt;good=mix and not cp
                c.update(n=1,copy=cp,dupe=t['dup'],zero=h==0,full=h==8,mix=mix,good=good,hits=h,q=q,trunc=t['truncated'],old=key in previous,within=key in keys,fresh=(mode,sk) not in psh,sz=fmt[0],aux=fmt[1],big=fmt[2],flag=fmt[3],late=late,refhit=freeze(obj) in refs,usePos=pos,badPos=pos*(not good),invalidFlip=adv>E and no[k]+f<=E,posCopy=cp and adv>E,copyFlip=cp and adv>E and no[k]+f<=E,mixedRetry=mix and late,absAll=wt*abs(adv),goodpos=pos*good,badpos=pos*(not good),locGoodpos=wt*max(0,lv[k])*good,locBadpos=wt*max(0,lv[k])*(not good))
                keys.add(key);shapes.add((mode,sk))
        assert next(fs,None) is None and c['n']+c['bad']==z['proposals'] and c['copy']==z['copies']
        previous.update(keys);psh.update(shapes)
        lastpool=pool;prevfront=z['next_frontier']
        rr.append(c)
    span=min(60,(N//3)//6*6);assert span>=6
    windows=[rr,rr[:span],rr[-span:],rr[-8:]]
    def quant(p):return sorted(future)[int(p*(len(future)-1))]
    def block(v):
        t=summary(v)
        return [t[k] for k in 'n bad copy zero full mix good old sz aux shape cases fsum fabs dq dcopy mixedAll solverN'.split()]
    emit(name,[N,z['questions'],span,[agg(v) for v in windows],[reward(v) for v in windows],inherited,[quant(p) for p in (.1,.5,.9)],tasks(allx),{k:tasks(l) for k,l in types.items()},ind,[block(rr[i:i+30]) for i in range(0,N,30)]])
if __name__=='__main__':
    for pair in sys.argv[1:]:
        p,n=pair.rsplit(':',1)
        audit(p,int(n))
