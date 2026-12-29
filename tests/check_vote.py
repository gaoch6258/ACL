from unittest.mock import patch
from types import SimpleNamespace as NS
from verify_native import Stream,create,Memory,cycle
from majority import vote,key
import explore,networkx as nx
def ballot(a):
    return [([1],s,False) for s in a]
assert key('crux','True')!=key('crux','1')
assert key('crux','[1]')!=key('crux','(1,)')
assert key('erdos','<answer>+002</answer>')==2
for b in ('crux','erdos'):
    for n in (4,5,6,7,8):
        rows=ballot(['1']*n+['2']*(8-n))
        assert sum(vote(b,rows)[0])==(n if n>=5 else 0)
    rows=ballot(['1']*5+['?']*3)
    rows[0]=([1],'1',True)
    assert not vote(b,rows)[1]['accepted']
    assert not vote(b,ballot(['?']*8))[1]['accepted']
    class Student(Stream):
        def generate(self,gens):
            for g in gens:
                if g.n==8 and g.max_tokens in (512,1024):
                    yield ballot(['1']*5+['2']*3)
                else:yield from super().generate([g])
    e=create(b,None)
    e.unlabeled_training=True
    p=Student()
    p.backend=NS(omega_stream=True,calls=0)
    def fail(*a,**kw):raise AssertionError('oracle reached')
    e.grade=e._execute=fail
    m=Memory()
    with patch.object(explore,'draws',lambda p,g,*a:p.generate(g)),patch.object(nx,'triangles',fail),patch.object(nx,'diameter',fail),patch.object(nx,'number_connected_components',fail):
        for r in range(1,11):
            samples,z=cycle(p,e,NS(world=1),r,lambda _:None,30000,m,'F4')
            assert z['solver_samples']==480 and len(samples[2])==384
            ch=z['channels']
            assert ch['vote_total']==ch['vote_accepted']==ch['vote_mixed']==60
    print(b,'10 rounds without oracle, OK')
from majority import empo
from grpo_bank import blind_bank,schedule,COUNTS
import tempfile
from pathlib import Path
for b in ('crux','erdos'):
    ans=ballot(['1']*5+['2']*2+['?'])
    assert empo(b,ans)[0]==[5/8]*5+[2/8]*2+[0.]
    assert not empo(b,ballot(['2']*8))[1]['accepted']
    assert not empo(b,ballot(list(map(str,range(8)))))[1]['accepted']
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'train.jsonl'
        path.write_text('{"question":"Q","id":"1"}\n')
        ref=blind_bank(path,b)
        path.write_text('{"question":"Q","id":"1","gold":"unused"}\n')
        assert blind_bank(path,b)==ref and ref[0].gold is None
        assert sum(len(batch) for _,_,batch in schedule(list(range(COUNTS[b])),False))==30000
    print(b,'training split, vote and EMPO checks OK')

import os
with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='0'):
    from train_fixed import update
from rsi.core.types import Task
for bench in ('crux','erdos'):
    e=create(bench,None)
    e.grade=fail
    be=NS(check_preemption=lambda:0)
    p=NS(render=str,encode=lambda s:[1],backend=be,generate=lambda gs:[ballot(['1']*5+['2']*3) for g in gs])
    for method in ('TTRL','EMPO'):
        be.stream_stats=[dict(groups=8,peak=24)]
        seen=[]
        learner=NS(accumulate=seen.extend,step=lambda _:1.,last_role_norms={'answer':1.})
        with patch.dict(os.environ,INA_ARM=method):
            z=update(e,p,learner,None,[Task('Q',None,str(i)) for i in range(8)])
        assert z['informative']==8 and len(seen)==64 and len(z['pseudo'])==8
        print(bench,method,'unlabeled solver batch OK')
