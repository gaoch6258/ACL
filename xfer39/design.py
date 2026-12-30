"""Seeded design shared by every source. No samples or scores enter assignment."""
import random,hashlib,math
from collections import Counter
def plan(s,i):
    rng=random.Random(f'xfer39:{s}:{i}:layout')
    out=[]
    for k in range(3):
        omit=rng.sample(range(4),4)
        for j in range(4):
            # Index of the draft in the next matrix, self row and chosen inspired row.
            ctrl=omit.index(j)
            row=rng.choice([v for v in range(4) if v!=ctrl])
            out.append((4*((k+1)%3)+j,4*k+ctrl,4*k+row))
    assert sorted(a for a,b,c in out)==sorted(b for a,b,c in out)==list(range(12))
    return out

def advantage(vs):
    assert len(vs)==8 and set(vs)<={0,1}
    p=sum(vs)/8
    return [(v-p)/(math.sqrt(8*p*(1-p)/7)+1e-4) for v in vs]

def compare(rows):
    ref=rows['self']
    assert ref['total']==800 and ref['n']==576
    pairs={}
    for src,r in rows.items():
        assert r['total']==800 and r['n']==576 and r['start']==ref['start']
        assert r['matched']==ref['matched'] and r['tests']==ref['tests']
        if src=='self':continue
        pairs[src]=dict(delta_q=(r['q16']-ref['q16'])/(576*16),
                        delta_acc_pp=(r['correct']-ref['correct'])/8,
                        correct=r['correct'],self_correct=ref['correct'])
    return pairs
