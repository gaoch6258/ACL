"""Run the real graph curriculum, feedback, credit and serialization without GPUs."""
import json,random,pickle
from types import SimpleNamespace as NS
from unittest.mock import patch
from verify_native import Stream,create,Memory,cycle
from field_budget import BANDS
import higher,explore

def run(arm):
    e=create("erdos",None)
    rng=random.Random(17)
    e.grade=lambda t,s:NS(correct=rng.randrange(2),answer_key=0)
    mem=Memory()
    out=[]
    p=Stream()
    p.backend=NS(calls=0,omega_stream=True)
    with patch.object(explore,'draws',lambda p,gens,*args:p.generate(gens)):
        for r in range(1,11):
            if r==2:mem=pickle.loads(pickle.dumps(mem))
            samples,z=cycle(p,e,NS(world=1),r,lambda i:None,30000,mem,arm,trial=True)
            assert len(samples[2])==384 and z["solver_samples"]==480
            assert z['band']==BANDS['erdos'][(r-1)%9]
            ch=z['channels']
            assert ch.get('feedback_cells',0)==(48 if r==10 and arm in higher.FEEDBACK else 0)
            if ch.get('feedback_cells'):assert ch['feedback_source_round']==1
            a=[t for b in z['sets'] if b['role']=='inspire' for t in b['items']]
            assert len(a)==12 and all(t['future']==t['treated']-t['control'] for t in a)
            if arm in higher.NO_DELAY:assert all(t['adv']==(-.5 if t['copy'] else 0.) for t in a)
            z.pop('arm')
            out.append(json.dumps(z,sort_keys=True,allow_nan=False))
    print(arm,'OK',flush=True)
    return out

if __name__=='__main__':
    d={arm:run(arm) for arm in higher.ERDOS}
    assert d['H0'][:9]==d['H0F'][:9] and d['H1'][:9]==d['H5'][:9]
    print('paired controls agree through round 9')
