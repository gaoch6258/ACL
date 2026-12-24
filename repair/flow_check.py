"""Offline shape and adapter integration tests. These do not replace the CUDA gates."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
def azr():
    import knight_azr as k
    from accept import audit
    from collections import Counter
    class Roll:
        def gen(self,tag,ps,n,cap):
            assert n=={'az-estimate':8,'az-solve':1,'az-propose':1}[tag]
            return [[dict(y=str(i),ids=[i],stop='stop') for i in range(n)] for _ in ps]
    k.validate=lambda *a:({'x':{'x':'0'}},None)
    k.propose=lambda *a,**kw:'Q'
    k.ask=lambda *a:'solve'
    k.reward=lambda k,t,a: 1. if a['y']=='0' else -.5
    state=dict(revision=2,step=0,pools={role:[{'p':{},'x':{}}] for role in k.ROLES})
    rows,d=k.azr(Roll(),'knights',state,32)
    audit(d,rows)
    assert len(rows)==48 and set(d['proposal_scores'])=={.875}
    for k,v in d['branches'].items():assert v['hits']==v['new']==v['estimate_hits']==8
    print('PASS Knights probes, separate learner, three branches')
def gz():
    import phased, tasks_ko
    from contracts import names
    import json
    samples={'crux':'xs):\n    return len(xs)+1\nCall: f([2,3,4])',
             'knights':'not B","B":"C","C":"A and B"}',
             'omega6':'gcd","a":45,"b":18}',
             'erdos':'6,"edges":[[1,2],[2,3],[3,4],[4,5]],"task":"components"}'}
    ids=list(names({'A':'not B','B':'C','C':'A and B'}).values())
    answers={'crux':'<answer>4</answer>','knights':f' {ids[0]} is a knight\n(2) {ids[1]} is a knave\n(3) {ids[2]} is a knave</answer>',
             'omega6':r'\boxed{9}</answer>','erdos':'<answer>2</answer>'}
    class E:
        epoch='0/'
        def chat(self,s):return str(s)
        def gen(self,tag,ps,n,cap,*args):
            a=answers[b]
            if tag in ('generate','regenerate'):
                a=samples[b]+'</question><hint>Compare alternative assignments and eliminate contradictions.</hint>'
            elif tag.endswith('-hard'):a='Careful analysis of the instance. '+a
            return [[dict(y=a,ids=[len(a)],stop='stop') for _ in range(n)] for _ in ps]
    class F:
        def serve(self,*a):pass
        def delta(self,ps,hs,hard):return {(i,0):float(i) for i in range(len(ps))}
        def train(self,k,rows):assert len(rows)==128;return {'grad':1}
    sys.argv.append('--smoke')
    phased.dpo=lambda f,rows:dict(live=len(rows))
    for b in ['erdos','knights','omega6','crux']:
        rows,d=phased.gzero(E(),F(),b,dict(step=0),400)
        assert len(rows)==96 and d['pool_valid']==96 and d['accepted_pairs']==48
        print('PASS',b,d['audit'])
if __name__=='__main__':(azr if sys.argv[2]=='azr' else gz)()
