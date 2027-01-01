"""CPU contracts. The plurality and the author's claim are deliberately wrong."""
import json
import os
import torch
from transformers import AutoTokenizer
from types import SimpleNamespace
from contracts import names
from online import one
from vd import VOTES

class Fixture:
    def __init__(self, size):
        self.tok = AutoTokenizer.from_pretrained('/models/Qwen3-'+size+'B-Base')
        self.net = SimpleNamespace(logits_processor=torch.nn.Identity())
    def chat(self, text): return text
    def serve(self, role='solver'): self.role = role
    def train(self, role, rows):
        assert role=='proposer' and len(rows)==16 and rows[0]['adv']>0
        return dict(live=len(rows))
    def gen(self, tag, ps, n, cap):
        def a(text): return dict(y=text,stop='stop',ids=[self.token])
        logits = self.net.logits_processor(torch.zeros(1,151936))
        if tag in ('generate','regenerate'):
            assert self.role=='proposer' and n==1 and torch.isneginf(logits).sum()>10000
            self.token = self.tok.encode('1',add_special_tokens=False)[0]
            assert logits[0,self.token]==0
            text = json.dumps(self.data)+r'</question> \boxed{999}'
            return [[a(text if i==0 else 'invalid')] for i in range(len(ps))]
        assert self.role=='solver' and not torch.isneginf(logits).any()
        assert len(ps)==1 and '999' not in ps[0]
        if tag.startswith('vd-vote'):
            assert n==VOTES
            return [[a(self.bad)]*(n-4)+[a(self.good)]*4]
        assert n==8 and tag=='solver'
        return [[a(self.bad)]*5+[a(self.good)]*3]

def run(size):
    os.environ['GB_Q23']=size
    e=Fixture(size)
    x=dict(A='not B',B='A and B')
    a,b=names(x).values()
    for domain, data, good, bad in [
            ('knights',x,f' {a} is a knight\n(2) {b} is a knave</answer>',f' {a} is a knave\n(2) {b} is a knight</answer>'),
            ('omega6',dict(kind='gcd',a=384,b=228),r'\boxed{12}',r'\boxed{3}'),
            ('crux',dict(code='def f(x): return sum(x[::2])',x=[1,2,3]),'<answer>4</answer>','<answer>5</answer>'),
            ('erdos',dict(n=4,edges=[[0,1],[1,2]],query='components'),'<answer>2</answer>','<answer>3</answer>')]:
        e.data,e.good,e.bad=data,good,bad
        rows,d=one(e,e,'vd',domain,dict(step=1),1)
        assert len(rows)==8 and d['results'][0]['h']==3 and d['results'][0]['consensus']==max(4,VOTES-4)
        assert all(r['adv']<0 for r in rows[:5]) and all(r['adv']>0 for r in rows[5:])
        assert d['proposer']['mask']['digest']!=d['curriculum']['mask']['digest']
        assert not e.net.logits_processor._forward_hooks
        print(size,domain,d['proposer']['mask'])
if __name__=='__main__':
    for s in ['4','8']: run(s)
