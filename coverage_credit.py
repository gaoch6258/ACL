"""CRUX H1C. Apply historical structure counts to B only, never to A's contrast."""
from collections import Counter
from math import sqrt
from set_credit import credit

def key(band,t):
    return (band,tuple(t['obj']['ops']))

def weighted(memory,band,items):
    counts=getattr(memory,'completed_structures',{})
    scored=[]
    for t in items:
        n=counts.get(key(band,t),0)
        v=t['utility']/sqrt(1+n)
        t.update(coverage_prior=n,coverage_q=v)
        scored.append(dict(t,utility=v))
    credit('A3',scored)
    for t,w in zip(items,scored,strict=True):
        t['reward']=w['reward']

def remember(memory,band,edits):
    assert len(edits)==48
    if not hasattr(memory,'completed_structures'):
        memory.completed_structures=Counter()
    memory.completed_structures.update(key(band,t) for t in edits if t['complete_mixed'])
