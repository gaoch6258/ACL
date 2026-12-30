from types import SimpleNamespace as NS
from verify_native import Stream,create,Memory,cycle
from majority import vote,key
def fail(*args):raise AssertionError('oracle')
class Test(Stream):
    def generate(self,gens):
        for g in gens:
            if g.n==8 and g.max_tokens==2048:
                yield [([1],r'\boxed{+01}' if i<5 else r'\boxed{2}',False) for i in range(8)]
            else:yield from super().generate([g])
e=create('omega6',None)
e.unlabeled_training=True
e.grade=fail
for part in e.parts.values():
    part.unlabeled_training=True
    part.grade=fail
p=Test();p.backend=NS(omega_stream=True,calls=0)
memory=Memory()
for r in range(1,13):
    samples,z=cycle(p,e,NS(world=1),r,lambda _:None,30000,memory,'F4')
    ch=z['channels']
    assert ch['vote_total']==ch['vote_accepted']==ch['vote_mixed']==60 and z['solver_samples']==480
    print(r,z['band'],ch['vote_valid'])
assert key('omega6',r'\boxed{-1,000}')==-1000
assert not vote('omega6',[([1],r'\boxed{1}',i>=4) for i in range(8)])[1]['accepted']
