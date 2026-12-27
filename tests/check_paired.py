import random
from types import SimpleNamespace as NS
from unittest.mock import patch
from diagnostics.paired import block, digest
from verify_native import Stream,create,BaseKnights,Memory

class Synthetic(Stream):
    def generate(self, gens):
        for g in gens:
            assert g.sample_seed is not None
            self.r=random.Random(g.sample_seed)
            yield from super().generate([g])

def check():
    for name in ['crux','knights']:
        env = create(name,None) if name=='crux' else BaseKnights(None)
        env.grade=lambda task,s:NS(correct=0,answer_key=None)
        m=Memory()
        with patch('explore.draws',lambda policy,gens,*a:policy.generate(gens)):
            a,b=[block(Synthetic(),env,NS(world=1),lambda i:None,m,100001) for _ in range(2)]
            assert not m.data and digest(a)==digest(b)
            assert a['fallback']==dict(A=12,draft=12,self=12,inspired=36)
            assert len(a['matrices'])==3 and all(not x['I'] for x in a['matrices'])
            args=(env,NS(world=1),lambda i:None,m,100001)
            bank=block(Synthetic(),*args,capture=True)
            b,c=[block(Synthetic(),*args,early=bank) for _ in range(2)]
            assert digest(b)==digest(c) and b['control']==a['control']
            assert all(sorted(x['labels'])==[0,0,1,1] and x['delta']==0 for x in b['matrices'])
            print(name, 'paired deterministic replay passed')

if __name__=='__main__':check()

def compare_test():
    from diagnostics.compare import compare
    import copy
    meta=dict(arm='H0',stage=300,bench='crux',mode='E3',script='unit',device='cpu',prefix='warm')
    matrices=[dict(labels=[1,0,0,1],S=.1,T=.1,I=0.,early=.1,early_net=0.,delta=0.) for i in range(3)]
    a=[dict(block=i,band=i%4,control='same',matrices=copy.deepcopy(matrices)) for i in range(16)]
    b=copy.deepcopy(a)
    for row in b:
        for cell in row['matrices']:
            cell.update(T=.2,I=.1,delta=.1)
    report=compare((meta,a),(dict(meta,arm='H1'),b))
    assert abs(report['results']['difference_in_changes']['mean']-.1)<1e-9
    b[2]['control']='drift'
    try:compare((meta,a),(dict(meta,arm='H1'),b))
    except AssertionError:pass
    else:raise AssertionError('drift ignored')
    print('paired comparison and drift rejection passed')

if __name__=='__main__':compare_test()

def drift_test():
    from diagnostics.paired import verify_replay
    base=dict(audit=[('C5',321,'prompt-hash','out-hash')],stats=dict(q=3))
    import json
    verify_replay(base,json.loads(json.dumps(base)))
    for changed,reason in [(dict(base,stats=dict(q=4)),'root.stats.q'),
                           (dict(base,audit=[('C5',321,'prompt-hash','other')]),'drift=output')]:
        try:verify_replay(base,changed)
        except AssertionError as exc: assert reason in str(exc)
        else:raise AssertionError('replay drift ignored')

if __name__=='__main__':drift_test()

def check_children():
    from diagnostics.paired import seeded_children
    from rsi.policy.policy import Gen
    batches=[]
    def gen(req):
        assert all(g.n==1 for g in req)
        batches.append(len(req))
        return [[(g.prompt,g.sample_seed)] for g in req]
    gs=[Gen(str(i),n,32,sample_seed=1000011001+i*16) for i,n in enumerate([8,16,4,8])]
    out=list(seeded_children(gen,gs))
    assert batches==[24,12]
    assert [len(a) for a in out]==[8,16,4,8]
    assert len({s for group in out for _,s in group})==36
    assert all(a[0]==(g.prompt,g.sample_seed) for a,g in zip(out,gs))
    assert [list(seeded_children(gen,[g]))[0] for g in gs]==out

if __name__=='__main__':check_children()

def position_test():
    from diagnostics.paired import PositionNoise
    import torch
    logits=torch.tensor([-.7,0.,1.,float('-inf')])
    p=PositionNoise(1000011001,.8)
    assert p.position_seed(4095)<PositionNoise(p.seed+1,.8).position_seed(0)
    first=p([],logits)
    assert torch.equal(first,p([],logits))
    assert not torch.equal(first,p([0],logits))
    assert not torch.equal(first,PositionNoise(1000011002,.8)([],logits))
    draws=torch.tensor([PositionNoise(1000011001+i,.8)([],logits).argmax().item() for i in range(5000)])
    assert torch.allclose(draws.bincount(minlength=4).float()/len(draws),(logits/.8).softmax(0),atol=.025)
    print('position sampler replay, mask and distribution passed')

if __name__=='__main__':
    try:import torch
    except ImportError:print('position test requires torch on target')
    else:position_test()
