"""CPU contract checks, no answers or training data from the test sets."""
import json
import torch
import arms
class Fake:
    def __init__(self):
        self.value=torch.nn.Parameter(torch.tensor(0.))
        self.opt=torch.optim.Adam([self.value])
        self.params={'x':self.value};self.steps={'solver':0}
        self.model=torch.nn.Identity();self.tokenizer=self
    def select(self,*a):pass
    def encode(self,*a,**kw):return [1]
    def batches(self,xs):return [xs]
    def _forward(self,x):
        t=torch.tensor([[s.completion_ids[0]] for s in x])
        return self.value*t,torch.ones_like(t)
    def chat(self,p):return p
    def serve(self,*a):pass
    def train(self,r,rows):return {'live':len(rows),'grad':1.}
    def probe_logp(self,p):return [0.]*len(p)
    def gen(self,tag,ps,n,cap,*args):
        out=[]
        for i,p in enumerate(ps):
            t=' '.join(['Calculate the value carefully from the complete relationships.']*2)+r' \boxed{3}'
            if tag in ('generate','regenerate','probe-init'):
                if n==1:t=json.dumps(dict(A='not B',B='not C',C='not A or not B'))
                else:t=f'Compute {tag} {i}.</question><hint>count</hint>'
            if tag.endswith('hard'):t='Try multiplying all the numbers step by step, checking each partial answer. '+r'\boxed{2}'
            out.append([dict(ids=[int(not tag.endswith('hard'))],y=t,stop='stop') for _ in range(n)])
        return out
if __name__=='__main__':
    f=Fake()
    for method in ['gate','gzero','cp']:
        st={'step':0}
        rows,d=arms.gate(f,'knights',st,3) if method=='gate' else getattr(arms,method)(f,f,'omega6',st,3)
        assert 0<len(d['results'])<=3
        assert sum(r['role']=='solver' for r in rows)==8*len(d['results'])
        if method=='gzero':assert f.value.item()>0
        print(method,len(d['results']))
