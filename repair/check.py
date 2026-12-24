"""CPU regression against an already built isolated overlay. No generated code execution."""
import ast, math, sys, json, re
from pathlib import Path
from collections import Counter
from legacy_share import fix
az,omega,gz,legacy=map(Path,sys.argv[1:])

def get(src,names):
    mod=ast.parse(src.read_text())
    mod.body=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(mod.body)==len(names)
    exec(compile(mod,str(src),'exec'),globals())

get(az/'domains.py', ['check','unpack','literal','decode'])
get(az/'play.py',['pretty'])
get(az/'azr_domains_v2.py',['display','learnability'])
get(omega/'azr_domains_v2.py',['finish_object','start_object'])
for v in [[3,4],{'v':[3]},'[3,4]',True,1,None,0.75,'string','"item"']:
    obj={'code':'def f(x): return x','x':repr(v)}
    for _ in range(4):
        obj=decode('crux',display({'x':obj}))
        assert obj['x']==repr(v)
assert [learnability(i) for i in range(9)]==[-.5,.875,.75,.625,.5,.375,.25,.125,-.5]
FIELDS={'gcd':'a b'}
assert json.loads(finish_object('gcd',{'y':'24,"b":8}</answer>'})['y'])==dict(kind='gcd',a=24,b=8)
assert not finish_object('gcd',{'y':'24,"b":8}'})['y']
get(gz/'phased.py',['shares'])
get(legacy/'methods.py',['cluster_share'])
qs=['example A alpha 1','example A alpha 1','x y z','q w a']
v=cluster_share(qs)
assert shares(qs)==v=={0:.5,1:.5,2:.25,3:.25}
body=fix((legacy/'arms.py').read_text())
s=body[body.index('    penalties=cluster_share(qs)'):]
exec('if True:\n'+s[:s.index('    avg=statistics.mean(scores)')],(out:=dict(globals(),qs=qs,scores=[1.]*4)))
assert out['scores']==[.5,.5,.75,.75]
print('PASS 36 typed round trips, 9 reward levels, 2 JSON endings, indexed duplicate penalty')

