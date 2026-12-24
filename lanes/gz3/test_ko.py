from tasks_ko import *
from heldout import Panel
from contracts import knight_input
import json,sys
H='Compare alternative assignments and eliminate contradictions.'
def reject(b,x,h=H):
    try:canonical(b,json.dumps(x) if isinstance(x,dict) else x,h)
    except (KeyError,ValueError,TypeError,SyntaxError):return
    raise AssertionError(x)
def sample(s):return dict(y=s,stop='stop',ids=[1])
K='knights';O='omega6'
for x in [dict(A='B',B='A'),dict(A='not B',B='A'),dict(A='B',B='Z'),dict(A='A',C='not B'),
          dict(A='not B',B='C',C='A or B'),dict(A='A()',B='A'),'{"A":"B","B":"A","A":"not B"}']:reject(K,x)
q,x,_=canonical(K,'{"A":"not B","B":"C","C":"A and B"}',H)
ids=list(names(x).values())
assert audit_gold(K,x)==encode(dict(zip(ids,['knight','knave','knave'])))
s=f' {ids[0]} is a knight\n(2) {ids[1]} is a knave\n(3) {ids[2]} is a knave</answer>'
assert answer(K,sample(s),x)==('',audit_gold(K,x))
assert answer(K,sample(s.replace(ids[0],'Unknown')),x)[0]
assert answer(K,sample(s.replace(ids[1],ids[2])),x)[0]
assert ask(None,K,q,H).endswith(ask(None,K,q).split('Question: ')[-1])
cases=[(dict(kind='gcd',a=27,b=18),9),(dict(kind='factors',n=66),3),
       (dict(kind='rank',m=[[1,2,3],[2,4,6]]),1),(dict(kind='det',m=[[1,3],[2,4]]),998),
       (dict(kind='linear2',m=[[2,1],[1,1]],b=[7,4]),3),(dict(kind='polygon',colors='RRBB',shift=2),2)]
for x,y in cases:
    q,z,f=canonical(O,json.dumps(x),H)
    assert f==x['kind'] and audit_gold(O,z)==y
    assert answer(O,sample('\\boxed{'+str(y)+'}</answer>'),z)==('',y)
    reject(O,x,'The answer is 2.')
for x in [dict(kind='gcd',a=-1,b=2),dict(kind='gcd',a=True,b=4),dict(kind='factors',n=49),
          dict(kind='rank',m=[[1,2],[3]]),dict(kind='det',m=[[1,2,3],[3,4,1]]),
          dict(kind='linear2',m=[[1,1],[2,2]],b=[2,4]),dict(kind='linear2',m=[[2,0],[0,1]],b=[1,2]),
          dict(kind='polygon',colors='BBR?',shift=1),dict(kind='polygon',colors='BRB',shift='completions'),
          dict(kind='det',m=[[1,2],[3,4]],gold=1),dict(kind='gcd',a=90,b=126)]:reject(O,x)
assert answer(O,sample(r'\boxed{1}\boxed{2}'),{})[0]
p=Panel(K)
assert len(p.holdout('test'))==500 and all(knight_input(t.prompt).endswith('<answer>\n(1)') for t in p.holdout('test'))
p=Panel(O)
assert set(p.families)=={x['kind'] for x,_ in cases} and [len(p.holdout(s)) for s in ['test_in','test_out']]==[600,300]
print('KO_CONTRACTS_OK')
