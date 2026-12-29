"""CRUX 4B. Same 500 optimizer rounds and 30,000 solved groups."""
import os,json,math
ARM=os.getenv("ACT29_ARM","")
SHARED=ARM=="AB"
def widths(r):
    assert 1<=r<=500
    if ARM=='W2':return [2]*5
    if ARM=='W8':
        if r==500:return [8,2]
        return [8] * (1 if r%3==0 else 2)
    return [4]*3
def groups(r):
    w=widths(r)
    return [4*len(w),4*sum(w)]
def total(r):return sum(sum(groups(i)) for i in range(1,r+1))
def describe(meta):
    assert ARM in ('AB','W2','W8') and meta['arm']=='F4' and meta['size']==4
    assert meta['config']['env']['name']=='crux' and total(500)==30000
    meta.update(paper_arm=ARM,acceptance_rounds=[1,3,10],share_ab=SHARED)
def accept(out,meta,step):
    from native_check import verify
    ck=verify(out,step)
    assert (out/'zero.json').stat().st_size>2
    ev=[json.loads(v) for v in (out/'evals.jsonl').read_text().splitlines()]
    assert ev and all(x['agents']['C']['total']==800 and x['eval_max_seqs']==24 and not x['eval_preemptions'] for x in ev)
    rows=[json.loads((out/'rounds'/f'round-{r:06d}.json').read_text()) for r in range(1,step+1)]
    for i,row in enumerate(rows,1):
        assert row['questions']==total(i) and row['round']==i and not row['train_preemptions']
        assert row['solver_samples']==8*sum(groups(i)) and row['unique']==sum(groups(i))
        assert [s['groups'] for s in row['stream']]==groups(i)
        assert all(s['tokens']>0 and s['peak']==24 for s in row['stream'])
        assert row['h_active']==[True,True,True]
        u=row['ranks'][0]['updates']
        assert all(math.isfinite(z['norm']) for z in u)
        if SHARED:assert u[1].get('shared_with')==0
        assert row['channels']['vd_samples']>0
    speed=total(step)/sum(r['unique']/r['qph'] for r in rows)
    if step>=3:
        assert any(r['ranks'][0]['updates'][2]['norm']>0 for r in rows)
        assert speed>=100 or sum(x['tokens'] for r in rows for x in r['stream'])/sum(x['sec'] for r in rows for x in r['stream'])>=300
    return dict(arm='F4',paper_arm=ARM,groups=total(step),trial_qph=speed,sha256=ck,sources=meta['sources'])
