from structure import *
def reject(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,KeyError,SyntaxError):return
    raise AssertionError(args)
q='def f(x): return x+1\nCall: f(7)'
h='Evaluate the addition directly.'
assert canonical('crux',q,h)[1][1]=='7'
for bad in ('Write a function.', 'def f(x):return x','def f(x):return x\nCall: f(1,2)','def f(x):return x\nCall: f(z)','def f(x):return print(x)\nCall: f(1)'):
    reject(canonical,'crux',bad,h)
for hint in ('Predict f(3).','Given that the answer is three.','How many triangles are there?','<answer>1</answer>'):
    reject(canonical,'crux',q,hint)
for b in EX:
    for example in re.findall(r'<question>(.*?)</question>',EX[b],re.S):reject(canonical,b,example,h)
base=dict(n=5,edges=[[1,2],[2,3],[3,1]],task='components')
for kw in [dict(task='diameter'),dict(task='triangles'),dict(task='triangles',target=7),dict(edges=[[1,1]]),dict(edges=[[1,2],[2,1]]),dict(n=True)]:
    reject(graph,json.dumps(dict(base,**kw)))
for kw,want in [({},3),({'task':'triangles','target':1},1),({'task':'diameter','edges':[[1,2],[2,3],[3,4],[4,5]]},4)]:
    assert audit_gold('erdos',graph(json.dumps(dict(base,**kw)))[1])==want
for b in EX:
    assert answer(b,dict(y='<answer>4</answer>',stop='stop'))==('',4)
    for y in ('Hint: <answer>4</answer>','<answer>x</answer>','4','<answer>3</answer> <answer>4</answer>'):
        assert answer(b,dict(y=y,stop='stop'))[0]
assert typed(1)!=typed(True)
print('GZ2_STRUCTURE_OK')
