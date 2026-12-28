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
        assert {m['script'],n['script']} <= {'4debd6a16910004f8ddab7a1d81139ece24b42232f15e987ab7f7145f8677c85','ac54a7f35098f83b75a504d5e4bb06c9193fe5dc1faf004086f68c94a5868a31'}
        diffs=[]
        for i in range(100001,100017):
            p,q=[read(d/f'{i}.json') for d in (x,y)]
            assert p['control']==q['control'] and p['band']==q['band']
            if not r:assert p['replay']==q['replay']
            diffs.append(fmean(j['I']-k['I'] for j,k in zip(p['matrices'],q['matrices'],strict=True)))
        print(json.dumps(dict(r=r,partner=m['partner'],matched=len(diffs),delta=fmean(diffs),wins=sum(d>0 for d in diffs))))
if __name__=='__main__':compare(*(Path(i) for i in sys.argv[1:]))
