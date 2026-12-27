"""CPU smoke tests including the native graph parser and a restart in a protected phase."""
import json, pickle, random
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from verify_native import Stream,create,Memory,cycle,BaseKnights
import final_three as f, final_two, explore, higher

def phases():
    class Adapter:
        def __init__(self):
            self.params={'x':torch.tensor([0.])}
        def adapter_state(self):
            return {k:v.clone() for k,v in self.params.items()}
    b=Adapter()
    ref=None
    for r in range(500):
        if r in (4,6,39,40,44,46,199,221):
            ref=pickle.loads(pickle.dumps(ref))
            b=Adapter()
        b.params['x'].fill_(r)
        ref=f.prepare(b,r,ref,'cpu')
        if r%40<4:
            assert ref is None and not hasattr(b,'stage_anchor')
        else:
            assert b.stage_anchor['x'].item()==r//40*40+4 and b.stage_beta==.2

    t=torch.ones(2,dtype=torch.bfloat16)
    mock=NS(params={'x':t},opt=NS(state={t:{'step':torch.tensor(1.)}}))
    x=higher.state_digest(mock)
    mock.opt.state[t]['step']+=1
    assert higher.state_digest(mock)!=x

def run(bench):
    arm='F3'
    f.config(arm,bench,4)
    try:
        f.config(arm,bench,8)
    except AssertionError:
        pass
    else:
        raise AssertionError('unexpected 8B arm')
    p=Stream()
    p.backend=NS(omega_stream=True,calls=0)
    env=BaseKnights(None) if bench=='knights' else create(bench,None)
    rng=random.Random(23)
    env.grade=lambda task,text:NS(correct=rng.randrange(2),answer_key=0)
    mem=Memory()
    def generate(policy,gens,mode,seed,numeric,c):
        if mode=='E3' and not numeric:
            c['vd_samples']+=1
            c['vd_calls']+=1
        for g in gens:
            if g.prompt.endswith('{"edits":['):
                d=json.loads(g.prompt.split('Draft: ')[1].splitlines()[0])
                edges={tuple(sorted(e)) for e in d['edges']}
                u,v=next(((u,v) for u in range(d['n']) for v in range(u+1,d['n']) if (u,v) not in edges),(0,1))
                txt=json.dumps(['drop' if (u,v) in edges else 'add',u,v])+']}'
                yield [(policy.encode(txt),txt,False)]*g.n
            else:
                yield next(policy.generate([g]))
    rows=[]
    with patch.object(explore,'draws',generate):
        for r in range(1,11):
            if r==6:mem=pickle.loads(pickle.dumps(mem))
            samples,z=cycle(p,env,NS(world=1),r,lambda _:None,30000,mem,arm)
            assert len(samples[2])==384 and z['solver_samples']==480
            mask=[True]*3
            protected=r>4
            b=dict(norm=int(mask[1]),roles={},frozen=not mask[1],local=dict(stage_kl=(r-5)*.001) if protected else {})
            b['local']['tokens']=24
            z.update(ranks=[dict(updates=[{},b,{}])],b_stage_beta=.2 if protected else 0.,h_active=mask,
                     h_frozen={},cuda_peak_allocated=10,
                     stream=[dict(groups=n,peak=24,tokens=10) for n in (12,48)])
            rows.append(json.loads(json.dumps(z)))
    meta=dict(arm=arm,delayed=True,config=dict(env=dict(name=bench)),sources={},sampling='E3')
    for n in (3,10):
        ev=dict(test_in=dict(total=600),test_out=dict(total=300)) if bench=='omega6' else dict(total=dict(knights=500,crux=800,erdos=296)[bench])
        final_two.check_early(meta,rows[:n],[dict(agents=dict(C=ev))])
        f.check(rows[:n],bench)
    print(arm,bench,'ok',flush=True)

if __name__=='__main__':
    phases()
    for bench in f.TASKS:run(bench)
