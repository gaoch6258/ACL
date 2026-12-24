import json, math
from collections import Counter
from runtime import save

def accept(b,out,st,rows,e,f):
    rec=[json.loads(p.read_bytes()) for p in sorted((out/'rounds').glob('round-??????.json'))]
    grad=Counter();new=Counter();hits=Counter();samples=Counter()
    rate=3600*st['q']/sum(sum(x['timing'][0].values()) for x in rec)
    for x in rec:
        assert x['solver_samples']==x['unique']
        assert not any(z['preemptions'] for z in x['cost'])
        for part in x['stats']['branch_norms']:
            for k,n in part.items():
                assert math.isfinite(n)
                grad[k]+=n>0
        for k,y in x['detail']['branches'].items():
            new[k]+=y['new'];hits[k]+=y['hits'];samples[k]+=y['estimate_hits']
    proof=dict(rate=rate,hits=hits,estimates=samples,grad=grad,new=new)
    save(out/'health.json',proof)
    print('P1_GATE',proof,flush=True)
    kinds=('deduction','abduction','induction')
    if st['step']<3 or not all(new[k] and hits[k] and grad['solver-'+k] for k in kinds):return False
    if not any(grad['proposer-'+k] for k in kinds) or rate<dict(omega6=260,crux=480,erdos=300,knights=240)[b]:return False
    f.serve();e.epoch='eval/'
    e.gen('concurrency',[e.chat('Give the integer two.')]*25,1,16,True)
    p=e.meter[-1]
    assert p['limit']==24 and not p['preemptions'] and p['before']==p['restored']
    save(out/'schedule.json',p)
    return True

def watch(out,st):
    if st['step']%16:return
    ds=[json.loads((out/'rounds'/('round-%06d.json'%i)).read_bytes())['detail'] for i in range(st['step']-15,st['step']+1)]
    warnings=[]
    for k in ('deduction','abduction','induction'):
        if not sum(x['branches'][k]['hits'] for x in ds):warnings.append(k+' no hits')
        if not sum(x['branches'][k]['new'] for x in ds):warnings.append(k+' no supply')
    if warnings:
        print('P1_ALERT',warnings,flush=True)
        save(out/'alerts'/str(st['step']),warnings)

