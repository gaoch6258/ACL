"""Matched downstream interventions on a sealed CRUX grid38 survey."""
import json,sys,time,random
from pathlib import Path
from gridplan import design
from shared import Runtime,sha,read,stable,refs,lean,nr,digest,band
from target import state_digest,solve,train

def survey(src,r):
    meta=read(src/'identity.json')
    pin=meta['pins'][str(r)]
    manifest=read(src/'manifest.json')
    assert len(manifest)==768 and (src/'complete.json').is_file()
    rows=[];bank={}
    for i in range(256):
        name=f'r{r}/b{i:04}.json'
        assert sha(src/name)==manifest[name]
        b=read(src/name)
        assert (b['pin'],b['identity'],b['index'])==(pin,digest(meta),i)
        a={z['chain']:z['items'] for z in b['stats']['sets'] if z['role']=='inspire'}
        assert len(b['rows'])==12
        for t in b['rows']:
            item=a[t['chain']][t['row']]
            assert item['key']==t['key'] and t['band']==band(i)
            rows.append(t)
            if not (t['copy'] or t['overlap']):bank.setdefault(t['key'],lean(item))
    return pin,rows,bank

def panel(x,s,i,inputs):
    tag=(s,i)
    h=refs(x.memory,s,i)
    drafts,ds=x.fill(i,1,[(t,None,None) for t in h],(tag,'draft'))
    exp,_=solve(x,1,inputs,(tag,'B'))
    specs=[(h[j//4],drafts[j],dict(t,**exp[j])) for j,t in enumerate(inputs)]
    items,stats=x.fill(i,1,specs,(tag,'edit'))
    scores,_=solve(x,2,items,(tag,'quality'))
    return dict(items=items,score=scores,band=band(i),layout=list(range(12)),
                keys=[t['key'] for t in inputs],hist=digest(h),drafts_hash=digest(drafts),
                stats=stats,draft_stats=ds,attempts=exp)

def run(formal,src,root,r):
    assert r in (40,200,400)
    d=root/f'r{r}';d.mkdir(parents=True,exist_ok=True)
    pin,rows,bank=survey(src,r)
    cases=design(rows,3800+r)
    proto=digest([pin,sha(src/'manifest.json'),[sha(Path(__file__).with_name(k+'.py')) for k in ('gridtrain','shared','target','gridplan','design')]])
    stable(d/'design.json',dict(id=proto,cases=cases))
    records={}
    if cases:
        x=Runtime('nd',formal,d,stage=r)
        assert x.ident['pins']=={str(r):pin}
        locked=[state_digest(b) for b in x.g[:2]]
        x.router.select(2)
        ev=d/'pre';ev.mkdir(exist_ok=True)
        if not (d/'pre.json').exists():
            x.pol.backend.calls=0
            pre=nr.evaluate(x.env,x.pol,x.comm,['test'],x.env.solver_max_tokens,ev,0,0)['test']
            assert pre['total']==800 and x.pol.backend.check_preemption()==0
            nr.atomic(d/'pre.json',pre)
        pre=read(d/'pre.json')
        total=16*len(cases)*3;done=0;elapsed=0
        def tick(phase,n=0,secs=0,**kw):
            rate=(done+n)*3600/(elapsed+secs) if elapsed+secs else 0
            nr.atomic(root/'progress.json',dict(arm='GRIDTRAIN31',bench='crux',stage=r,phase=phase,
                done=done+n,total=total,rate=rate,eta_h=(total-done-n)/rate if rate else None,
                time=int(time.time()),case=name,rep=s,**kw))
            if nr.stopping:raise SystemExit(75)
        for s in (3801,3802,3803):
            for name,case in cases.items():
                out=d/str(s)/name
                tag=digest([proto,s,name,case])
                stable(out/'condition.json',dict(id=tag))
                f=out/'result.json'
                if not f.is_file():
                    x.g[2].load_state(x.start['adapter'],None)
                    x.publish()
                panels=[]
                for i in range(12):
                    j=i%4
                    keys=case['keys'][j*12:j*12+12]
                    random.Random(s*100+i).shuffle(keys)
                    p=out/'blocks'/f'b{i:02d}.json'
                    if not p.is_file():
                        assert not f.exists()
                        t=time.monotonic()
                        z=panel(x,s,i,[bank[k] for k in keys])
                        nr.atomic(p,dict(z,id=tag,i=i,seconds=time.monotonic()-t))
                    z=read(p)
                    assert z['id']==tag and z['keys']==keys and z['i']==i and z['band']==band(i)
                    panels.append(z);elapsed+=z['seconds'];done+=1;tick('paired')
                ident=digest([tag,panels])
                if not f.exists():
                    a=train(x,s,out,panels,ident,tick,steps=3)
                    assert locked==[state_digest(b) for b in x.g[:2]]
                    nr.atomic(f,dict(a,delta_pp=(a['correct']-pre['correct'])/8))
                result=read(f)
                assert result['id']==ident and result['n']==144 and result['total']==800
                stable(d/'same-start.json',dict(start=result['start'],tests=result['tests']))
                stable(d/f'drafts-{s}.json',dict(matched=result['matched']))
                records[f'{s}/{name}']=result
                elapsed+=result['seconds'];done+=4;tick('tested')
        x.pol.close()
    stable(d/'complete.json',dict(id=proto,records=records,missing=35-len(cases)))
    if r==400:
        stable(root/'complete.json',{str(t):sha(root/f'r{t}/complete.json') for t in (40,200,400)})
        nr.atomic(root/'progress.json',dict(arm='GRIDTRAIN31',state='done',stage=400,time=int(time.time()),cases=sum(len(read(root/f'r{t}/complete.json')['records']) for t in (40,200,400))))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
