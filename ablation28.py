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

def verify(arm,rows):
    ms=.25
    for r,row in enumerate(rows,1):
        aa=sorted([g for g in row['sets'] if g['role']=='inspire'],key=lambda x:x['chain'])
        items=[t for g in aa for t in g['items']]
        src=[t['future'] for t in items]
        if arm=='F4IMM':src=[t['hits']*(8-t['hits'])/16 for t in items]
        if arm=='F4ABS':src=[t['treated'] for t in items]
        gated=src.copy()
        for k in (0,4,8):
            v=src[k:k+4]
            if max(v)-min(v)<=1e-9:gated[k:k+4]=[0.]*4
        valid=[i for i,t in enumerate(items) if not t['copy']]
        ids=[items[i]['credit_idx'] for i in valid]
        assert sorted(ids)==valid
        if arm=='F4SHUF' and len(valid)>1:assert all(i!=j for i,j in zip(valid,ids))
        for i,t in enumerate(items):
            j=t['credit_idx']
            if arm!='F4SHUF':assert i==j
            y=gated[j]/(ms+1.e-6)**.5
            if arm in ('F4ND','F4SELF') or (arm=='F4SHUF' and len(valid)<2):y=0.
            if t['copy']:y=-.5
            assert abs(t['adv']-y)<1.e-6
        assert row['channels']['inspired_inputs']==(0 if arm=='F4SELF' else 36)
        ms=.95*ms+.05*mean(x*x for x in src)
