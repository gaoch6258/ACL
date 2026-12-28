"""F4. Schedule is indexed by the absolute, one-based round (including resumes)."""
from collections import Counter
from statistics import fmean
import math

ARMS = ('F4', 'F4ND', 'F4U')
PINS = sorted(set(range(0,501,25)) | {1,40,41,76,77,80,81})
# 44 additional updates at 10/11-round spacing. The offset balances the five bands.
EVEN=tuple(46+10*i+(20*i+3)//43 for i in range(44))
def update_b(step,arm='F4'):
    assert 1 <= step <= 500
    if arm=="F4U":return step<=40 or step in EVEN
    return step <= 40 or (step-1)%40 >= 36

def boundary(step,arm='F4'):
    return step > 1 and update_b(step,arm) != update_b(step-1,arm)

def config(arm,bench,size):
    assert arm in ARMS and size in (4,8)
    if arm=='F4U':
        assert bench=='knights' and size==4
        return dict(warm=40,even_rounds=list(EVEN),total_b=84,pins=PINS,revision='paired_names_history')
    assert arm=='F4' or (bench=='crux' and size==4)
    return dict(warm=40,cycle=40,slow_updates=4,total_b=84,pins=PINS,
                revision=dict(knights='paired_names_history',crux='E3',erdos='free',omega6='structural')[bench])

def summary(stats,bench,step):
    a=[x for g in stats['sets'] if g['role']=='inspire' for x in g['items']]
    b=[x for g in stats['sets'] if g['role']=='problem' for x in g['items']]
    assert len(a)==12 and len(b)==48
    def side(xs):
        return dict(n=len(xs),q=fmean(x['utility'] for x in xs),
                    hits=[sum(x['hits']==h for x in xs) for h in range(9)],
                    complete_mixed=sum(bool(x['complete_mixed']) for x in xs),
                    copies=sum(bool(x['copy']) for x in xs),
                    fallback=sum(x['attempt']>=2 for x in xs),
                    truncations=sum(x['truncated'] for x in xs))
    treated=side([x for x in b if not x['self_edit']])
    control=side([x for x in b if x['self_edit']])
    assert (treated['n'],control['n'])==(36,12)
    delta=treated['q']-control['q']
    assert math.isclose(delta,stats['h_D'],abs_tol=1e-7)
    out=dict(update_b=update_b(step,stats['arm']),transition=boundary(step,stats['arm']),treated=treated,control=control,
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
