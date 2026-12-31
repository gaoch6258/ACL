import random
from types import SimpleNamespace as NS
from unittest.mock import patch
from check_paired import Synthetic, BaseKnights, create, Memory, block, digest
from diagnostics.trajectory import nc,summarize
for name,arm in [('knights','F3'),('crux','F2')]:
    env=create(name,None) if name=='crux' else BaseKnights(None)
    env.grade=lambda task,s:NS(correct=0,answer_key=None)
    m=Memory()
    real=nc.cycle
    with patch('explore.draws',lambda policy,gens,*a:policy.generate(gens)),patch.object(nc,'cycle',lambda *a: real(*a[:-1],arm)):
        a,b=[block(Synthetic(),env,NS(world=1),lambda i:None,m,100001) for _ in range(2)]
        assert digest(a)==digest(b)
        report=summarize([a['stats']])
        assert report['inspired']['n']==36 and report['self']['n']==12
        print(arm,'replay OK')
