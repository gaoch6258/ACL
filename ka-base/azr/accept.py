import json,hashlib
from collections import Counter

def audit(d,rows):
    checks={}
    for k in ('deduction','abduction','induction'):
        a=[r for r in d['results'] if r['kind']==k]
        fresh=[r for r in a if not r['replayed']]
        unique={json.dumps(r['t'].get('x',r['t']),sort_keys=True) for r in fresh}
        checks[k]=dict(attempted=sum(r['role']=='proposer-'+k for r in rows),
                       new=len(fresh),unique=len(unique),replayed=len(a)-len(fresh),
                       hits=sum(x['train_hit'] for x in a),estimate_hits=sum(x['h'] for x in fresh),mixed=sum(0<x['h']<8 for x in a),
                       malformed=sum(x['malformed'] for x in a))
    d['branches']=checks
    print('P0_BRANCHES',checks,flush=True)

def accept(b,out,st,rows):
    stats=[json.loads(p.read_bytes()) for p in sorted((out/'rounds').glob('round-??????.json'))]
    grad=Counter()
    hits=Counter()
    fresh=Counter()
    for r in stats:
        for v in r['stats']['branch_norms']:
            for k,n in v.items():
                if n>0:grad[k]+=1
        for k,m in r['detail']['branches'].items():
            hits[k]+=m['hits']
            fresh[k]+=m['new']
    print('P0_CHECK',dict(grad),dict(hits),dict(fresh),flush=True)
    kinds=('deduction','abduction','induction')
    return st['step']>=2 and all(hits[k] and grad['solver-'+k] and fresh[k] for k in kinds) and any(grad['proposer-'+k] for k in kinds)
