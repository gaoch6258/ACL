from check_paired import Synthetic,Memory,Stream,create,NS,patch
from diagnostics.cross import cells,scored,block,nc
import json
assert [len(cells(k))*16 for k in ['TIME','TIMEND','XPLAY']]==[240,240,960]
env=create('crux',None)
env.grade=lambda task,s:NS(correct=0,answer_key=None)
m=Memory()
comm=NS(world=1)
real=nc.cycle
def run(tape):return block(Synthetic(),env,comm,lambda i:None,m,110001,tape)
with patch('explore.draws',lambda policy,gens,*a:policy.generate(gens)):
    for i in range(1,5):real(Stream(),env,comm,i,lambda i:None,60,m,'F4')
    with patch.object(nc,'cycle',lambda *a:real(*a[:-1],'F4')):
        z,t=scored(run,{})
        t=json.loads(json.dumps(t))
        for lanes in [('draft','control'),('draft','origin'),tuple(t)]:
            zz,tt=scored(run,{k:t[k] for k in lanes})
            assert zz==z
        print('F4 controls, cross partner, scoring replay and plan lengths OK')
