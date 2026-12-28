"""Run on two output directories with the same frozen partner pin, in order F2, F2ND."""
from pathlib import Path
from statistics import fmean
import sys,json
def read(p):return json.loads(p.read_text())
def compare(a,b):
    for r in range(0,401,100):
        x,y=[d/f'r{r}' for d in (a,b)]
        m,n=[read(d/'meta.json') for d in (x,y)]
        assert m['candidate']=='F2' and n['candidate']=='F2ND'
        assert all(m[k]==n[k] for k in ('prefix','partner','stage'))
        import hashlib
        assert m['script']==n['script']==hashlib.sha256(Path(__file__).with_name('inspiration.py').read_bytes()).hexdigest()
        diffs=[]
        for i in range(100001,100017):
            p,q=[read(d/f'{i}.json') for d in (x,y)]
            assert p['control']==q['control'] and p['band']==q['band']
            assert p['fixed_tape']==q['fixed_tape'] and p['scoring_verified'] and q['scoring_verified']
            if not r:assert p['shared_zero'] and q['shared_zero'] and p['replay']==q['replay']
            diffs.append(fmean(j['I']-k['I'] for j,k in zip(p['matrices'],q['matrices'],strict=True)))
        print(json.dumps(dict(r=r,partner=m['partner'],matched=len(diffs),delta=fmean(diffs),wins=sum(d>0 for d in diffs))))
if __name__=='__main__':compare(*(Path(i) for i in sys.argv[1:]))
