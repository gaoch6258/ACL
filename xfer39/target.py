"""Paired transfer. Only C updates, always from the same warm-up checkpoint."""
import time, sys, os, math, random, copy
from pathlib import Path
from collections import Counter
import native_run as nr
import torch
from rsi.envs.base import last_tag
from rsi.policy.policy import Gen
from rsi.policy.learner import TrainSample
from rsi.train.local_ckpt import LocalMirror
from higher import state_digest
from shared import (Runtime, SEEDS, SOURCES, stable, digest, refs, band, read, path,
                    progress, sha, seed)
from design import plan, advantage, compare

def solve(x,who,items,tag,training=False):
    x.router.select(who)
    tasks=[x.task(t) for t in items]
    jobs=[Gen(x.pol.render(t['prompt']),8,x.env.solver_max_tokens,
              sample_seed=seed(tag,'solve',j)) for j,t in enumerate(tasks)]
    assert len(jobs)==(48 if training else 12)
    data=[];samples=[]
    for task,g,ans in zip(tasks,jobs,x.pol.generate(jobs),strict=True):
        assert len(ans)==8 and all(a[0] for a in ans)
        votes=[];exp=Counter()
        for _,a,_ in ans:
            try:ok=int(x.env.grade(task['task'],a).correct)
            except (TypeError,ValueError,OverflowError,RecursionError):ok=0
            votes.append(ok)
            text=last_tag(a) or (a.strip().splitlines() or [''])[-1]
            exp[(text[:64].replace('<','[').replace('>',']'),bool(ok))]+=1
        if training:
            prompt=x.pol.encode(g.prompt)
            for (ids,_,_),v in zip(ans,advantage(votes),strict=True):
                samples.append(TrainSample(prompt,ids,v,1/384,None,'answer'))
        h=sum(votes)
        z=dict(hits=h,q16=h*(8-h),truncated=sum(int(a[2]) for a in ans),
               tokens=sum(len(a[0]) for a in ans))
        if who==1:z['experience']=[[a,v,n] for (a,v),n in exp.most_common()]
        data.append(z)
    x.pol.backend.check_preemption()
    return data,samples

def seal_bank(root,label,s,tests):
    d=root/('bank-'+label)
    meta=read(d/'identity.json')
    assert meta['tests']==tests and meta['label']==label
    producer=read(d/'producer.json')['identity']
    manifest=read(d/'complete.json') if (d/'complete.json').exists() else None
    items=[]
    for i in range(48):
        p=path(d,s,i)
        if manifest:assert sha(p)==manifest['files'][str(p.relative_to(d))]
        z=read(p)
        assert (z['identity'],z['label'],z['seed'],z['index'],z['band'])==(producer,label,s,i,band(i))
        assert len(z['items'])==12 and all(set(t)=={'obj','key','attempt','copy'} for t in z['items'])
        items.append(z['items'])
    return items

def edit(x,s,i,src,common,inputs):
    tag=(s,i)
    hist=refs(x.memory,s,i)
    layout=plan(s,i)
    data=None
    if src=='self':
        drafts,ds=x.fill(i,1,[(h,None,None) for h in hist],(tag,'draft'))
        rng=random.Random(seed(tag,'order'))
        drafts=sum([rng.sample(drafts[k:k+4],4) for k in range(0,12,4)],[])
    else:
        assert common['layout']==[list(t) for t in layout] and common['hist']==digest(hist)
        drafts=common['drafts']
        data,_=solve(x,1,inputs,(tag,'B'))
        inputs=[dict(t,**z) for t,z in zip(inputs,data,strict=True)]
    specs=[(hist[j//4],drafts[j],None if src=='self' else inputs[r]) for j,_,r in layout]
    items,stats=x.fill(i,1,specs,(tag,'edit'))
    scored,_=solve(x,2,items,(tag,'quality'))
    result=dict(items=items,score=scored,stats=stats,layout=layout,hist=digest(hist),
                drafts_hash=digest(drafts),input_hash=digest(inputs),attempts=data)
    if src=='self':result.update(drafts=drafts,draft_stats=ds)
    return result

def train(x,s,d,panels,info,tick,steps=12):
    assert steps in (3,12) and len(panels)==steps*4
    b=x.g[2]
    mirror=LocalMirror(d,x.cache/'ckpt',2)
    try:
        ck=mirror.resume_path()
        state=torch.load(ck,map_location='cpu',weights_only=False) if ck else None
        if state:
            assert state['id']==info and ck.name=="round-%06d.pt"%len(state['steps'])
        z=state or x.start
        b.model.set_adapter(nr.names[2])
        assert z['adapter'].keys()==b.params.keys() and all(v.requires_grad for v in b.params.values())
        b.load_state(z['adapter'],copy.deepcopy(z['optimizer']))
        start=state['start'] if state else state_digest(b)
        logs=state['steps'] if state else []
        if state:assert state_digest(b)==logs[-1]['after']
        x.publish()
        for k in range(len(logs),steps):
            t0=time.monotonic()
            torch.manual_seed(seed(s,k,'train'))
            block=panels[4*k:4*k+4]
            assert [p['band'] for p in block]==list('LSWD')
            answers,rows=solve(x,2,[t for p in block for t in p['items']],(s,k,'update'),True)
            assert len(rows)==384
            details=b.accumulate(rows)
            norm=b.step(x.comm)
            after=state_digest(b)
            assert math.isfinite(norm) and norm>0 and details['samples']>0
            assert after!=(logs[-1]['after'] if logs else start)
            assert all(math.isfinite(v) for v in b.last_role_norms.values())
            logs.append(dict(after=after,norm=norm,roles=b.last_role_norms,train=details,
                             answers=answers,seconds=time.monotonic()-t0))
            mirror.save(f'round-{k+1:06d}.pt',dict(id=info,start=start,steps=logs,
                        adapter=b.adapter_state(),optimizer=b.opt.state_dict()))
            x.publish()
            if k==0:mirror.flush()
            tick('update',len(logs),sum(z['seconds'] for z in logs),norm=norm,groups=48*(k+1))
        mirror.flush()
        assert mirror.resume_path().name==f'round-{steps:06d}.pt'
        x.router.select(2)
        x.pol.backend.calls=0
        dest=d/'heldout'
        dest.mkdir(exist_ok=True)
        t0=time.monotonic()
        ev=nr.evaluate(x.env,x.pol,x.comm,['test'],x.env.solver_max_tokens,dest,steps,48*steps)['test']
        assert ev['total']==800 and x.pol.backend.check_preemption()==0
        return dict(id=info,**ev,start=start,end=logs[-1]['after'],n=48*steps,
                    q16=sum(a['q16'] for p in panels for a in p['score']),
                    matched=digest([[p[k] for k in ('layout','hist','drafts_hash')] for p in panels]),
                    tests=x.ident['tests'],seconds=sum(z['seconds'] for z in logs)+time.monotonic()-t0)
    finally:mirror.close()

def run(label,formal,root):
    s=int(os.environ['X39_SEED'])
    assert s in SEEDS and label in ('q4','q8','o3')
    srcs=os.environ.get('X39_SOURCES','q4,nd,q8').split(',')
    assert srcs in [list(SOURCES),list(SOURCES[:3])]
    arms=['self']+srcs
    d=root/f'target-{label}'/str(s)
    d.mkdir(parents=True,exist_ok=True)
    total=61*len(arms)
    progress(d,'loading',0,total,0,seed=s)
    x=Runtime(label,formal,d,target=True)
    ident=digest([x.ident,sha(Path(__file__)),sha(Path(__file__).with_name('design.py')),s])
    stable(d/'protocol.json',dict(identity=ident,seed=s))
    raw={k:seal_bank(root,k,s,x.ident['tests']) for k in srcs}
    if label in srcs:assert read(root/('bank-'+label)/'identity.json')['pins']['500']==x.ident['pins']['500']
    elapsed=0;done=0
    records={};panels={}
    locked=[state_digest(b) for b in x.g[:2]]
    for arm in arms:
        out=d/arm
        bank=raw.get(arm,[None]*48)
        tag=digest([ident,arm,bank])
        stable(out/'condition.json',dict(identity=tag))
        data=[]
        # A previous condition may have updated C. Restore the exact warm-up adapter
        # before scoring another condition, including on partial restarts.
        if not (out/'result.json').exists():
            x.g[2].load_state(x.start['adapter'],None)
            x.publish()
        for i in range(48):
            f=out/'blocks'/f'b{i:03}.json'
            if not f.exists():
                assert not (out/'result.json').exists()
                t0=time.monotonic()
                z=edit(x,s,i,arm,None if arm=='self' else panels['self'][i],bank[i])
                z.update(identity=tag,index=i,band=band(i),seconds=time.monotonic()-t0)
                nr.atomic(f,z)
            z=read(f)
            assert z['identity']==tag and z['index']==i and z['band']==band(i)
            assert len(z['items'])==len(z['score'])==12
            if arm!='self':
                assert all(z[k]==panels['self'][i][k] for k in ('layout','hist','drafts_hash'))
                assert z['input_hash']==digest([dict(t,**a) for t,a in zip(bank[i],z['attempts'],strict=True)])
            data.append(z)
            done+=1;elapsed+=z['seconds']
            progress(d,'running',done,total,elapsed,seed=s,phase='paired',source=arm,block=i+1)
        panels[arm]=data
        info=digest([tag,data])
        def tick(phase,n,secs,**fields):
            progress(d,'running',done+n,total,elapsed+secs,seed=s,phase=phase,source=arm,**fields)
        f=out/'result.json'
        if not f.exists():
            result=train(x,s,out,data,info,tick)
            assert locked==[state_digest(b) for b in x.g[:2]]
            nr.atomic(f,result)
        r=read(f)
        assert r['id']==info and r['n']==576 and r['total']==800
        records[arm]=r
        done+=13;elapsed+=r['seconds']
        nr.atomic(d/'paired.json',dict(seed=s,target=label,delta=compare(records)))
        progress(d,'running',done,total,elapsed,seed=s,phase='tested',source=arm)
    assert done==total
    stable(d/('complete.json' if len(srcs)==4 else 'qwen-ready.json'),
           dict(seed=s,target=label,delta=compare(records),conditions={k:v['id'] for k,v in records.items()}))
    progress(d,'done',done,total,elapsed,seed=s,sources=srcs)
    x.pol.close()

if __name__=='__main__':run(sys.argv[1],*map(Path,sys.argv[2:]))
