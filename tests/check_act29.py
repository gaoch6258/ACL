from types import SimpleNamespace as NS
from unittest.mock import patch
from verify_native import Stream,create,Memory,cycle
import act29 as ac, final_four as f4, random, explore
assert ac.total(500)==30000
p=Stream()
p.backend=NS(omega_stream=True,calls=0)
e=create('crux',None)
m=Memory()
rng=random.Random(23)
e.grade=lambda task,text:NS(correct=rng.randrange(2),answer_key=0)
with patch.object(explore,'draws',lambda p,g,*a:p.generate(g)):
 for r in [*range(1,11),40,41,77,498,499,500]:
    samples,z=cycle(p,e,NS(world=1),r,lambda _:None,30000-ac.total(r-1),m,'F4')
    na,nc=ac.groups(r)
    assert z['unique']==na+nc and len(samples[2])==nc*8
    assert len(z['future'])==na
    z['h_D']=sum(z['future'])/na
    f4.summary(z,'crux',r)
    for t in z['sets']:
        assert all('adv' in i for i in t['items'])
print(ac.ARM,ac.total(500),'ok')
