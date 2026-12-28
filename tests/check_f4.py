"""Synthetic sampler, real environments and matrix construction, incl. resume."""
import pickle, json,random
from types import SimpleNamespace as NS
from unittest.mock import patch
from verify_native import Stream,create,BaseKnights,Memory,cycle
from field_budget import BANDS
import final_two,explore,final_four as f4,higher

def run(bench,arm):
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
        return policy.generate(gens)
    rows=[]
    with patch.object(explore,'draws',generate):
        for r in range(1,11):
            if r==len(BANDS[bench])+1:mem=pickle.loads(pickle.dumps(mem))
            samples,z=cycle(p,env,NS(world=1),r,lambda _:None,30000,mem,arm)
            assert len(samples[2])==384 and z['solver_samples']==480
            z['h_D']=sum(z['future'])/12
            z['f4']=f4.summary(z,bench,r)
            z.update(h_active=[True]*3,cuda_peak_allocated=10,stream=[dict(groups=n,peak=24,tokens=10) for n in (12,48)])
            rows.append(json.loads(json.dumps(z)))
    ev=dict(test_in=dict(total=600),test_out=dict(total=300)) if bench=='omega6' else dict(total=dict(knights=500,crux=800,erdos=296)[bench])
    meta=dict(arm=arm,delayed=arm!='F4ND',f4=f4.config(arm,bench,4),config=dict(env=dict(name=bench)),sources={},sampling='E3')
    for n in (3,10):
        final_two.check_early(meta,rows[:n],[dict(agents=dict(C=ev))])
    print(bench,arm,'ok',flush=True)
    return rows
assert sum(f4.update_b(i) for i in range(1,501))==84
assert [i for i in range(1,100) if f4.boundary(i)]==[41,77,81]
assert higher.active('F4',41)==higher.active('F4ND',41)==(True,False,True)
assert higher.active('F4',77)==(True,True,True)
for bench in BANDS:
    x=run(bench,'F4')
    if bench!='crux':continue
    nd=run(bench,'F4ND')
    for arm,weight in [('F4L2',2.),('F4L05',.5)]:
        assert all(higher.active(arm,s)==higher.active('F4',s) for s in range(1,501))
        count=0
        for base,off,scaled in zip(x,nd,run(bench,arm),strict=True):
            assert base['future']==off['future']==scaled['future']
            assert base['draft_only']==off['draft_only']==scaled['draft_only']
            for b,v in zip(base['sets'],scaled['sets'],strict=True):
                if b['role']!='inspire':
                    assert b==v
                    continue
                for t,z in zip(b['items'],v['items'],strict=True):
                    assert z['adv']==(-0.5 if t['copy'] else weight*t['adv'])
                    count+=int(z['adv']!=t['adv'])
        assert count>0
        for b,size in [('erdos',4),('crux',8)]:
            try:f4.config(arm,b,size)
            except AssertionError:pass
            else:raise AssertionError('invalid configuration accepted')
