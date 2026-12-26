"""Compare late-vs-early A gains to the same-stage H0 change, by replay block."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def panel(path):
    meta=json.loads((path/'meta.json').read_text())
    manifest=json.loads((path/'complete.json').read_text())
    rows=[]
    for i in range(100001,100017):
        f=path/f'{i}.json'
        data=f.read_bytes()
        assert hashlib.sha256(data).hexdigest()==manifest[f.name]
        row=json.loads(data)
        assert row['block']==i and len(row['matrices'])==3
        rows.append(row)
    return meta,rows


def compare(a,b):
    ma,ra=a
    mb,rb=b
    assert ma['arm']=='H0' and ma['stage'] in [300,500]
    assert all(ma[k]==mb[k] for k in ['stage','bench','mode','script','device','prefix'])
    assert len(ra)==len(rb)==16
    for x,y in zip(ra,rb):
        assert all(x[k]==y[k] for k in ['block','band','control']),'draft/self drift'
        for i,j in zip(x['matrices'],y['matrices']):
            assert i['labels']==j['labels'] and i['S']==j['S']
    def values(rows,key):
        return np.array([[m[key] for m in row['matrices']] for row in rows]).mean(axis=1)
    labels=np.array([x['band'] for x in ra])
    strata=[np.flatnonzero(labels==label) for label in np.unique(labels)]
    assert len(strata)==(4 if ma['bench']=='crux' else 5)
    rng=np.random.default_rng(1701)
    # The three matrices in a single rollout share the draft generation batch.
    indices=[rng.choice(ix,(10000,len(ix))) for ix in strata]
    def estimate(x):
        samples=np.mean([x[ix].mean(axis=1) for ix in indices],axis=0)
        return dict(mean=float(np.mean([x[ix].mean() for ix in strata])),
                    interval95=np.quantile(samples,[.025,.975]).tolist())
    result={k:estimate(values(rb,k)) for k in ['T','S','I','early','early_net','delta']}
    result['H0_delta']=estimate(values(ra,'delta'))
    result['difference_in_changes']=estimate(values(rb,'delta')-values(ra,'delta'))
    return dict(arm=mb['arm'],bench=mb['bench'],stage=mb['stage'],blocks=16,matrices=48,
                metric='equal-weight bands, paired block bootstrap, one training seed',results=result)


if __name__=='__main__':
    assert __debug__
    print(json.dumps(compare(*[panel(Path(p)) for p in sys.argv[1:]]),indent=2,allow_nan=False))
