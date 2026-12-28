from check_paired import Synthetic,Memory,Stream,create,NS,patch
from diagnostics.inspiration import nc,block,digest,summarize
from field_budget import BANDS
env=create('crux',None)
env.grade=lambda task,s:NS(correct=0,answer_key=None)
m=Memory()
comm=NS(world=1)
real=nc.cycle
with patch('explore.draws',lambda policy,gens,*a:policy.generate(gens)):
    for i in range(1,len(BANDS['crux'])+1):
        real(Stream(),env,comm,i,lambda i:None,60,m,'F2')
    with patch.object(nc,'cycle',lambda *a:real(*a[:-1],'F2')):
        a,b=[block(Synthetic(),env,comm,lambda i:None,m,100001) for _ in range(2)]
        assert digest(a)==digest(b) and a['fallback']['draft']==6
        assert summarize([a['stats']])['inspired']['n']==36
        print('populated feedback and inherited columns OK')
