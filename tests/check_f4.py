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
    meta=dict(arm=arm,delayed=arm!='F4ND',config=dict(env=dict(name=bench)),sources={},sampling='E3')
    for n in (3,10):
        final_two.check_early(meta,rows[:n],[dict(agents=dict(C=ev))])
    print(bench,arm,'ok',flush=True)
    return [(z['future'],z['draft_only']) for z in rows]
assert sum(f4.update_b(i) for i in range(1,501))==84
assert [i for i in range(1,100) if f4.boundary(i)]==[41,77,81]
assert higher.active('F4',41)==higher.active('F4ND',41)==(True,False,True)
assert higher.active('F4',77)==(True,True,True)
for bench in BANDS:
    x=run(bench,'F4')
    if bench=='crux':assert x==run(bench,'F4ND')
    if bench=='knights':assert x==run(bench,'F4U')
from collections import Counter
u=[i for i in range(1,501) if higher.active('F4U',i)[1]]
assert u[:40]==list(range(1,41)) and len(u)==84 and u[-1]==496
assert sorted(Counter(x%5 for x in u).values())==[16,17,17,17,17]
assert {b-a for a,b in zip(u[40:],u[41:])}=={10,11}
