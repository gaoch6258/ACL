from check_paired import Synthetic,Memory,Stream,create,NS,patch
from erdos_distribution import score,compare,block,nc,measure
from field_budget import BANDS
env=create('erdos',None)
env.grade=lambda task,s:NS(correct=0,answer_key=None)
m=Memory()
comm=NS(world=1)
real=nc.cycle
with patch('explore.draws',lambda policy,gens,*a:policy.generate(gens)):
    for i in range(1,len(BANDS['erdos'])+1):
        real(Stream(),env,comm,i,lambda i:None,60,m,'H5')
    with patch.object(nc,'cycle',lambda *a:real(*a[:-1],'H5')):
        for r in range(101008,101017):
            def run(tape):return block(Synthetic(),env,comm,lambda i:None,m,r,tape)
            x,c=score(run)
            y,_=score(run,c)
            assert compare([x,y])==0 and len(measure(x))==48
            assert x['stats']['channels']['feedback_cells']==48
            print(r,x['band'])
