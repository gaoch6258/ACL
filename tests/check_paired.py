import random
from types import SimpleNamespace as NS
from unittest.mock import patch
from diagnostics.paired import block, digest
from verify_native import Stream,create,BaseKnights,Memory

class Synthetic(Stream):
    def generate(self, gens):
        for g in gens:
            assert g.sample_seed is not None
            self.r=random.Random(g.sample_seed)
            yield from super().generate([g])

def check():
    for name in ['crux','knights','erdos']:
        env = create(name,None) if name!='knights' else BaseKnights(None)
        env.grade=lambda task,s:NS(correct=0,answer_key=None)
        m=Memory()
        with patch('explore.draws',lambda policy,gens,*a:policy.generate(gens)):
            a,b=[block(Synthetic(),env,NS(world=1),lambda i:None,m,100001) for _ in range(2)]
            assert not m.data and digest(a)==digest(b)
            assert a['fallback']==dict(A=12,draft=12,self=12,inspired=36)
            assert len(a['matrices'])==3 and all(not x['I'] for x in a['matrices'])
            args=(env,NS(world=1),lambda i:None,m,100001)
            bank=block(Synthetic(),*args,capture=True)
            b,c=[block(Synthetic(),*args,early=bank) for _ in range(2)]
            assert digest(b)==digest(c) and b['control']==a['control']
            assert all(sorted(x['labels'])==[0,0,1,1] and x['delta']==0 for x in b['matrices'])
            print(name, 'paired deterministic replay passed')

if __name__=='__main__':check()

def compare_test():
    from diagnostics.compare import compare
    import copy
    meta=dict(arm='H0',stage=300,bench='crux',mode='E3',script='unit',device='cpu',prefix='warm')
    matrices=[dict(labels=[1,0,0,1],S=.1,T=.1,I=0.,early=.1,early_net=0.,delta=0.) for i in range(3)]
    a=[dict(block=i,band=i%4,control='same',matrices=copy.deepcopy(matrices)) for i in range(16)]
    b=copy.deepcopy(a)
    for row in b:
        for cell in row['matrices']:
            cell.update(T=.2,I=.1,delta=.1)
    report=compare((meta,a),(dict(meta,arm='H1'),b))
    assert abs(report['results']['difference_in_changes']['mean']-.1)<1e-9
    b[2]['control']='drift'
    try:compare((meta,a),(dict(meta,arm='H1'),b))
    except AssertionError:pass
    else:raise AssertionError('drift ignored')
    from field_budget import BANDS
    meta.update(bench='erdos',stage=100)
    a=[dict(a[0],block=i,band=list(BANDS['erdos'][i%9])) for i in range(36)]
    b=[dict(x,matrices=b[0]['matrices']) for x in a]
    for off,on in [('H0','H1'),('H0F','H5')]:
        report=compare((dict(meta,arm=off),a),(dict(meta,arm=on),b))
        assert report['matrices']==108 and abs(report['results']['difference_in_changes']['mean']-.1)<1e-9
    try:compare((meta,a),(dict(meta,arm='H5'),b))
    except AssertionError:pass
    else:raise AssertionError('confounded contrast')
    print('paired comparison and drift rejection passed')

if __name__=='__main__':compare_test()
