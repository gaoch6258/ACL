"""Offline contracts for the two q23 adapters, synthetic fixtures only."""
from unittest.mock import patch
from types import SimpleNamespace
import json, random
import vd,soc
from contracts import names
from domains import knights
from lora_online import split_rows

def a(y):return dict(y=y,stop='stop',ids=[1])
def answer(t,y):
    return a('\n'.join((' ' if j==0 else f'({j+1}) ')+s+' is a '+('knight' if x=='K' else 'knave')
                       for j,(s,x) in enumerate(zip(names(t['x']).values(),y)))+'</answer>')
class Fixture:
    def __init__(self):
        self.x={'A':'not B','B':'A and B'}
        self.t=dict(x=self.x,y=knights(self.x),family='knights')
        self.tags=[]
    def chat(self,p):return p
    def gen(self,tag,ps,n,cap):
        self.tags.append(tag)
        if tag=='generate':
            assert n==16 and len(ps)==2
            return [[a(json.dumps(self.x))]*2+[a('invalid')]*14 for _ in ps]
        if tag=='soc-difficulty':
            assert n==8
            return [[answer(self.t,'NN')]*n if i%2==0 else [answer(self.t,self.t['y'])]*n for i in range(len(ps))]
        assert tag=='solver' and n==8
        return [[answer(self.t,self.t['y'])]*3+[a('bad')]*5 for _ in ps]

def test_gate():
    e=Fixture()
    state=dict(step=4,soc_pool=[e.t]*soc.CAPACITY,seed_count=32)
    rows,log=soc.gate(e,'knights',state,32)
    assert log['recent']==4 and len(state['soc_pool'])==soc.CAPACITY
    assert log['proposal_scores']==([1.]+[0.]*15)*2
    assert all(t['h']==3 for t in log['results'])
    assert e.tags==['generate','soc-difficulty','solver']
    assert len(rows)==96 and all(len(p)==24 for p in split_rows(rows))
    assert all(abs(sum(t['adv'] for t in rows[i:i+16]))<1.e-5 for i in [64,80])
    other=json.loads(json.dumps(state))
    assert soc.gate(Fixture(),'knights',other,1)==soc.gate(Fixture(),'knights',state,1)

def test_vd():
    for n in (8,9,10):
        assert [h for h in range(n+1) if vd.accepted(h,n)]==list(range(3,n-2))
        assert vd.score(1,n,.8)==0. and vd.score(4,n,0)==4/n
        def gen(tag,ps,m,cap):
            return [[a(r'\boxed{3}') if i==0 or j%2 else a(r'\boxed{7}') for j in range(m)] for i in ps]
        tasks=[(i,{'y':3}) for i in range(2)]
        for early in (False,True):
            with patch.multiple(vd,VOTES=n,EARLY=early,PAIRED=(n==10 and not early)):
                h,l,stats=vd.ballot(SimpleNamespace(gen=gen),'regenerate','omega6',tasks,[0,1])
                assert not vd.accepted(h[0],n) and vd.accepted(h[1],n)
                assert l==[(7*n//10+1 if early else n),n]
                if vd.PAIRED:assert stats['paired']['8']['overlap']==1
                _,l,_=vd.ballot(SimpleNamespace(gen=gen),'generate','omega6',tasks,[0,1])
                assert l==[n,n]

if __name__=='__main__':
    test_gate()
    test_vd()
    print('SOC_VD_P0_OK')
