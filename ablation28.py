"""ACT: interventions on F4, holding the sampling and student budget fixed."""
from statistics import mean
import random
ARMS=('F4ND','F4IMM','F4SHUF','F4ABS','F4SELF')
def assign(arm,r,panels):
    items=[x for g in panels for x in g['items']]
    assert len(items)==12
    score=dict(F4IMM='raw_q',F4ABS='treated').get(arm,'future')
    for i,t in enumerate(items):
        t['credit_idx']=i
        t['credit_value']=t[score]
    if arm=='F4SHUF':
        # Whole round = one band. Permute the actual update signals (after
        # flat-set gating). Keep copies and all invalid penalties in place.
        for g in panels:
            values=[x['future'] for x in g['items']]
            if max(values)-min(values)<=1.e-9:
                for t in g['items']:t['credit_value']=0.
        ids=[i for i,t in enumerate(items) if not t['copy']]
        if len(ids)>=2:
            gen=random.Random(f'ina-shuffle-17-{r}')
            perm=ids.copy()
            while any(a==b for a,b in zip(ids,perm)):gen.shuffle(perm)
            raw=[x['credit_value'] for x in items]
            for i,j in zip(ids,perm):
                items[i].update(credit_idx=j,credit_value=raw[j])
        elif ids:items[ids[0]]['credit_value']=0.
    return [x[score] for x in items]

