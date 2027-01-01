import itertools,sys,random
from ka01 import allow,labels
sys.path.insert(0,'ka-base/octobase')
from domains import knights
assert knights({'A':'B','B':'A or not A'})=='KK'
assert knights({'A':'not B','B':'A or not A'})=='NK'
assert labels('(1) Alice is a knight\n(2) Jim is a knave')==['KN']
for seed in range(100):
 rng=random.Random(seed); ledger={}
 for i in range(120):
  y=rng.choice(['NN','KK','KN','NK'])
  allow(ledger,'solver',{'y':y})
  assert 10*ledger.get('ka01_solver_homogeneous',0)<=ledger.get('ka01_solver_accepted',0)
assert not allow({},0,{'pairs':[['A','KN'],['B','KK']]})
print('KA01 exact quota tests OK')
