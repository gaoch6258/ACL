import os,random,json
from types import SimpleNamespace as NS
from unittest.mock import patch
import higher
from verify_native import Stream,create,BaseKnights,Memory,cycle
from rsi.policy.learner import Learner
import torch

def test_roles():
    import explore
    def sample(p,gens,*args):
        return p.generate(gens)
    for bench in ['knights','crux']:
        for arm in higher.ARMS:
            if arm=='H0F':continue
            e=BaseKnights(None) if bench=='knights' else create(bench,None)
            rnd=random.Random(1)
            e.grade=lambda task,txt:NS(correct=rnd.randrange(2),answer_key=None)
            memory=Memory()
            with patch.object(explore,'draws',sample):
                for r in (1,2,3):
                    samples,stats=cycle(Stream(),e,NS(world=1),r,lambda i:None,30000,memory,arm,trial=True)
                    assert len(samples[2])==384 and stats['solver_samples']==480
                    a=[t for b in stats['sets'] if b['role']=='inspire' for t in b['items']]
                    assert len(a)==12 and all(t['future']==t['treated']-t['control'] for t in a)
                    if arm=='H0':assert all(t['adv']==(-.5 if t['copy'] else 0.) for t in a)
                    if arm=='H5' and r==3:assert stats['channels']['feedback_cells']==48
                    json.dumps(stats,allow_nan=False)
            print('CPU',bench,arm,'ok')
    for arm,want in [('H3',[200,200,400]),('H2',[400,0,400]),('H4',[400]*3)]:
        assert list(map(sum,zip(*(higher.active(arm,r) for r in range(101,501)))))==want

if __name__=='__main__':test_roles()
