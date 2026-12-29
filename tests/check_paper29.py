import os,random
from unittest.mock import patch
from types import SimpleNamespace as NS
import explore,final_four as f4, paper29 as pp
from verify_native import Stream,create,Memory,cycle
from set_credit import quality
from higher import active
e=create('crux',None)
p=Stream()
p.backend=NS(omega_stream=True,calls=0)
m=Memory()
rng=random.Random(23)
e.grade=lambda task,text:NS(correct=rng.randrange(2),answer_key=0)
def generate(p,g,*args):return p.generate(g)
assert quality(0)==quality(pp.G)==0 and quality(pp.G//2)==1
with patch.object(explore,'draws',generate):
    for r in range(pp.START+1,pp.START+11):
        samples,row=cycle(p,e,NS(world=1),r,lambda _:None,30000,m,'F4')
        assert len(samples[2])==48*pp.G and row['solver_samples']==60*pp.G
        row['h_D']=sum(row['future'])/12
        summary=f4.summary(row,'crux',r)
        assert summary['update_b']==active('F4',r)[1]
        assert sum(summary['treated']['hits'])==36 and sum(summary['control']['hits'])==12
        if not pp.DELAY:assert not summary['signal']
        for g in row['sets']:
            if pp.ARM=='F4L4' and g['role']=='inspire':
                ds=[t['future'] for t in g['items']]
                live=max(ds)-min(ds)>1e-9
                for t in g['items']:
                    assert t['adv']==(-0.5 if t['copy'] else 4*(t['future']/t['future_scale'] if live else 0.))
            for t in g['items']:
                assert 0<=t['hits']<=pp.G and t['utility']==quality(t['hits'])
assert sum(f4.update_b(i) for i in range(1,501))=={'B1':51,'B16':216,'B40':464}.get(pp.ARM,40 if pp.FROZEN else 84)
print(pp.ARM,pp.G,'ok')
