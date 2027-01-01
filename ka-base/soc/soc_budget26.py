"""SoC GG+exec adaptation. Independent difficulty and fresh solver groups."""
import json
import random
from collections import Counter
import azr_domains_v2 as d
import knight_azr as k
from domains import solve
from runtime import CAP
from step import group

CAPACITY = 16384
SEEDS = 32
PROPOSALS = 16
ESTIMATE = 8
TRAIN = 8

def proposal(e,b,f,refs):
    return k.propose(e,'deduction',refs) if b=='knights' else d.propose(e,b,'deduction',f,refs)

def prompt(e,b,t):
    return k.ask(e,'deduction',t) if b=='knights' else d.ask(e,b,'deduction',t)

def check(b,f,a,rng):
    t,_=(k.validate(a,rng) if b=='knights' else d.validate(b,f,a,rng))
    if t is None:return None
    # CRUX already uses two independent sandbox processes in reuse.checked.
    if b!='crux' and solve(b,t['x'])!=t['y']:return None
    return dict(x=t['x'],y=t['y'],family=f)

def correct(b,t,a):
    value=(k.reward('deduction',t,a) if b=='knights' else d.reward(b,'deduction',t,a))
    return int(value==1.)

def bootstrap(e,b,rng):
    pool=[]
    seen=set()
    families=d.FAMILIES.get(b,('knights',))
    for j in range(32):
        f=families[j%len(families)]
        refs=rng.sample([x for x in pool if x['family']==f],min(2,sum(x['family']==f for x in pool))) if j%2 else []
        p=proposal(e,b,f,refs)
        for a in e.gen('soc-seed-'+str(j),[p],32,768)[0]:
            t=check(b,f,a,rng)
            if not t:continue
            key=json.dumps(t['x'],sort_keys=True)
            if key in seen:continue
            seen.add(key)
            pool.append(t)
            if len(pool)==SEEDS:return pool
    # A small, fully model-generated bank is preferable to fabricated tasks.
    if len(pool)<8:raise RuntimeError('insufficient unique executable SoC seeds: '+str(len(pool)))
    print('SOC_PARTIAL_SEEDS',len(pool),flush=True)
    return pool

def gate(e,b,st,limit):
    rng=random.Random(17+st['step'])
    if 'soc_pool' not in st:
        st['soc_pool']=bootstrap(e,b,random.Random(17))
        st['seed_count']=len(st['soc_pool'])
    pool=st['soc_pool']
    families=d.FAMILIES.get(b,('knights',))
    jobs=[]
    for j in range(2):
        f=families[(2*st['step']+j)%len(families)]
        source=[t for t in pool if t['family']==f]
        jobs.append((f,proposal(e,b,f,rng.sample(source,min(4,len(source))))))
    samples=e.gen('generate',[p for f,p in jobs],PROPOSALS,768)
    valid=[]
    scores=[[0.]*PROPOSALS for _ in jobs]
    for i,((f,_),xs) in enumerate(zip(jobs,samples)):
        for j,a in enumerate(xs):
            t=check(b,f,a,rng)
            if t:valid.append((i,j,t))
    # Keep full groups; leave at most eight training groups in the last partial batch.
    left=st.get('query_left',30000)
    assert left>0
    from ka01 import allow
    mix={}
    total_valid=len(valid)
    skip={(i,j) for i,j,t in valid[max(0,left-8):]}
    valid=valid[:max(0,left-8)]
    keep=[]
    for i,j,t in valid:
        if allow(mix,'screen',t):keep.append((i,j,t))
        else:skip.add((i,j))
    valid=keep
    if valid:
        diffs=e.gen('soc-difficulty',[prompt(e,b,t) for _,_,t in valid],ESTIMATE,CAP[b])
        for (i,j,t),g in zip(valid,diffs):
            scores[i][j]=1.-sum(correct(b,t,a) for a in g)/ESTIMATE
    fresh=[t for _,_,t in valid]
    pool.extend(fresh)
    del pool[:-CAPACITY]
    # Same max_new rule as author code. Use the bank only to fill vacancies.
    count=min(limit,8,left-len(valid))
    selected=rng.sample(fresh,min(count,len(fresh)))
    recent=len(selected)
    selected+=rng.sample(pool,count-recent)
    # Carry quota across rounds because the solver only receives 8 problems per round.
    ledger=st.setdefault('ka01_solver',{})
    keep=[]
    for i,t in enumerate(selected):
        if allow(ledger,'solver',t):keep.append((i,t))
    recent=sum(i<recent for i,t in keep)
    selected=[t for i,t in keep]
    if not selected:
        alternate=next((t for t in pool if len(set(t['y']))>1),None)
        if alternate is None:raise RuntimeError('KA01 empty mixed pool')
        assert allow(ledger,'solver',alternate)
        selected=[alternate]
    ps=[prompt(e,b,t) for t in selected]
    groups=e.gen('solver',ps,TRAIN,CAP[b])
    rows=[];results=[]
    for t,p,g in zip(selected,ps,groups):
        rs=[correct(b,t,a) for a in g]
        rows.extend(group(p,g,rs))
        results.append(dict(t=t,h=sum(rs),replayed=len(results)>=recent))
    for i,((_,p),xs,rewards) in enumerate(zip(jobs,samples,scores)):
        # Unqueried candidates receive no gradient and do not affect normalization.
        if skip:
            ix=[j for j in range(len(xs)) if (i,j) not in skip]
            if len(ix)<2:continue
            xs,rewards=[xs[j] for j in ix],[rewards[j] for j in ix]
        rows.extend(group(p,xs,rewards,'proposer'))
    return rows,dict(ka01=dict(mix,**ledger),results=results,proposal_scores=sum(scores,[]),gate='exec-hard-v2',
        valid=total_valid,screened_groups=len(valid),seeds=st['seed_count'],pool=len(pool),recent=recent,
        answers=Counter(str(t['y']) for t in selected) if b=='knights' else {},
        distinct=len(set(json.dumps(t['x'],sort_keys=True) for t in selected)))
