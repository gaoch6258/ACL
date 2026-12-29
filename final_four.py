"""F4. Schedule is indexed by the absolute, one-based round (including resumes)."""
from collections import Counter
from statistics import fmean
import math
import paper29 as pp

ARMS = ('F4', 'F4ND')
PINS = sorted(set(range(0,501,25)) | {1,40,41,76,77,80,81})
def update_b(step):
    assert 1 <= step <= 500
    if pp.ARM in pp.CADENCE and step>76:
        return (step-77)%40 < pp.CADENCE[pp.ARM]
    if pp.FROZEN and step>76:return False
    return step <= 40 or (step-1)%40 >= 36

def boundary(step):
    return step > 1 and update_b(step) != update_b(step-1)

def config(arm,bench,size):
    assert arm in ARMS and size in (4,8)
    assert arm=='F4' or (bench=='crux' and size==4)
    return dict(warm=40,cycle=40,slow_updates=4,total_b=84,pins=PINS,
                revision=dict(knights='paired_names_history',crux='E3',erdos='free',omega6='structural')[bench])

def summary(stats,bench,step):
    a=[x for g in stats['sets'] if g['role']=='inspire' for x in g['items']]
    b=[x for g in stats['sets'] if g['role']=='problem' for x in g['items']]
    assert len(a)==12 and len(b)==48
    def side(xs):
        return dict(n=len(xs),q=fmean(x['utility'] for x in xs),
                    hits=[sum(x['hits']==h for x in xs) for h in range(pp.G+1)],
                    complete_mixed=sum(bool(x['complete_mixed']) for x in xs),
                    copies=sum(bool(x['copy']) for x in xs),
                    fallback=sum(x['attempt']>=2 for x in xs),
                    truncations=sum(x['truncated'] for x in xs))
    treated=side([x for x in b if not x['self_edit']])
    control=side([x for x in b if x['self_edit']])
    assert (treated['n'],control['n'])==(36,12)
    delta=treated['q']-control['q']
    assert math.isclose(delta,stats['h_D'],abs_tol=1e-7)
    out=dict(update_b=update_b(step),transition=boundary(step),treated=treated,control=control,
             delta=delta,signal=sum(not t['copy'] and bool(t['adv']) for t in a),
             positive=sum(t['future']>0 for t in a),negative=sum(t['future']<0 for t in a),
             a_adv_rms=math.sqrt(fmean(t['adv']**2 for t in a)))
    if bench=='crux':
        keys=Counter()
        for t in b:
            if not t['complete_mixed']:continue
            o=t['obj']
            key=(str(stats['band']),tuple(str(x[0] if isinstance(x,list) else x).split('(')[0] for x in o['ops']))
            keys[str(key)]+=1
        out['mixed_structures']=dict(keys)
    return out
