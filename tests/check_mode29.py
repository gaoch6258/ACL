"""Synthetic vote and resume checks. No model, labels, training data or GPU needed."""
import itertools, random, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from majority import vote, unique_mode

def cast(*texts):
    items=[([1],x,False) for x in texts]
    return items + [([1],"1",True)]*(8-len(items))

for case, total in [
    (cast(),0), (cast("1"),0), (cast("1","2","3"),0),
    (cast("1","1","2","2"),0), (cast("1","1","1","2","2","2"),0),
    (cast("1","1","2","3"),2), (cast("1","1","1","2","2"),3),
    (cast("[1]","[ 1 ]","(1,)"),2), (cast("1","True","?"),0),
    (cast("?" , "?", "bad", "bad", "1"),0),
    (cast("1","1","1","1","2","2","2","2"),0), (cast(*["1"]*8),8)]:
    assert sum(unique_mode("crux",case)[0])==total
rng=random.Random(17)
for n in range(9):
    for labels in itertools.combinations_with_replacement(range(4),n):
        items=cast(*map(str,labels))
        rng.shuffle(items)
        a,info=unique_mode("crux",items)
        old,z=vote("crux",items)
        assert info["valid"]==n and info['strict_accepted']==z['accepted']
        assert info["informative"]==(0<sum(a)<8)
        if z['accepted']: assert old==a
        assert a==unique_mode("crux",items[::-1])[0][::-1]
print('mode29 vote checks passed')

# Inspect the dependency-free migration logic without loading CUDA.
import ast
script=ast.parse((Path(__file__).resolve().parents[1]/"train_fixed.py").read_text())
functions=[d for d in script.body if isinstance(d,ast.FunctionDef) and d.name in ('migration_meta','migration_state')]
ctx={}
exec(compile(ast.Module(body=functions,type_ignores=[]),'train_fixed.py','exec'),ctx)
new=dict(arm='TTRL',bench='crux',size=4,continuation={},sources={'train_fixed.py':'new','majority.py':'new','else.py':'unchanged'})
prior=ctx['migration_meta'](new)
z=dict(meta=prior,round=39,questions=1248,steps=8,miss=8,pending=False,calls=39,evals=[dict(questions=0),dict(questions=1024)])
assert ctx['migration_state'](z,new)
for diff in (dict(questions=1247),dict(calls=38),dict(steps=9),dict(miss=7),dict(meta=dict(prior,bench='erdos')),dict(meta=dict(prior,sources={})),dict(evals=[])):
    try:ctx['migration_state']({**z,**diff},new)
    except ValueError:pass
    else:raise AssertionError(diff)
assert not ctx['migration_state'](dict(z,meta=new,round=40,questions=1280),new)
print('mode29 checkpoint checks passed')
