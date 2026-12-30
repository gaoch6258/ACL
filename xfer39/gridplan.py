"""Select using only the support survey. A missing cell is never interpolated."""
from collections import defaultdict
import random

def design(rows,seed):
    pools=defaultdict(list)
    seen=set()
    for t in rows:
        if t['copy'] or t['overlap'] or t['key'] in seen:continue
        seen.add(t['key'])
        assert t['q16']==t['hits']*(8-t['hits']) and abs(t['gain48'])<=48
        pools[t['band'],t['hits']].append(t)
    cells={}
    for h in range(5):
        groups=[]
        for b in 'LSWD':
            u,v=pools[b,h],pools[b,8-h] if h<4 else []
            if len(u)+len(v)<12:break
            n=max(12-len(v),min(6,len(u)))
            groups.append([(a,k) for a,k in ((u,n),(v,12-n)) if k])
        if len(groups)<4:continue
        for level in range(-3,4):
            # Keep the same family and hits at each position across all gains.
            rng=random.Random(seed+h*17)
            chunks=[]
            for group in groups:
                for pool,n in group:
                    a=pool[:];rng.shuffle(a)
                    a.sort(key=lambda t:t['gain48'])
                    chunks.append((a,n))
            goal=round(level*.05*48*48)
            # Move up one order statistic at a time within strata. Stop at nearest support.
            positions=[list(range(n)) for a,n in chunks]
            cur=sum(t['gain48'] for a,n in chunks for t in a[:n])
            while cur<goal:
                choices=[]
                for k,(a,n) in enumerate(chunks):
                    idx=positions[k]
                    for j in range(n-1,-1,-1):
                        z=idx[j]
                        if z+1<(len(a) if j==n-1 else idx[j+1]):
                            step=a[z+1]['gain48']-a[z]['gain48']
                            choices.append((max(0,step-(goal-cur)),rng.random(),step,k,j))
                if not choices:break
                _,_,step,k,j=min(choices)
                if cur+step-goal>=goal-cur:break
                positions[k][j]+=1
                cur+=step
            if abs(cur-goal)>22:continue
            selected=[a[j] for (a,n),idx in zip(chunks,positions) for j in idx]
            assert len(set(t['key'] for t in selected))==48 and sum(t['gain48'] for t in selected)==cur
            cells[f'q{h*(8-h):02d}_g{level*5:+03d}']=dict(
                q16=h*(8-h),target=level*.05,actual=cur/2304,keys=[t['key'] for t in selected],
                hits=[t['hits'] for t in selected])
    # A comparison requires at least two supported levels.
    return {k:v for k,v in cells.items() if sum(r['q16']==v['q16'] for r in cells.values())>=2}
