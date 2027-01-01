"""Online short-answer variants. No task generator, replay bank or grader from RSI."""
import math
from runtime import CAP
from methods import cluster_share, vote_group
from step import group
from propose import question
from votes import solved,answer

def draw(m,b,e,opt,state,tag):
    opt.serve('solver' if m=='sqlm' else 'proposer')
    p=question(e,m,b,state.get('refs',[]))
    # Only the fresh pool after a Challenger update is batched. Keep the
    # Challenger reward group and the ten-vote filter unchanged.
    copies=8 if m=='rzero' and tag=='regenerate' else 1
    batches=e.gen(tag,[p]*copies,16 if m=='grsp' else 8,768)
    g=[proposal for batch in batches for proposal in batch]
    opt.serve()
    ts=solved(e,m,b,p,g,tag+'-screen')
    return p,g,ts

def solution(t):
    return t['ans'][t['choices'].index(t['vote'])]['y']

def frontier(e,opt,p,g,ts,state):
    bank=state['bank']
    pool={z['q']:z for z in bank}
    for t in ts:
        if t['h'] in (1,2):
            pool[t['q']]=dict(q=t['q'],solution=solution(t))
    state['bank']=list(pool.values())[-32:]
    probes=state['bank']
    cand=[t for t in ts if t['h'] and t['q'] not in pool]
    if len(probes)<2 or len(cand)<2:return [],[]
    pairs=[]
    for c in [None]+cand:
        for t in probes:
            msgs=[]
            if c:msgs=[dict(role='user',content=c['q']),dict(role='assistant',content=solution(c))]
            msgs.append(dict(role='user',content=t['q']))
            s=t['solution'].split('</think>')[-1].strip()
            pairs.append((e.chat(msgs)+s[:-220],s[-220:]))
    ll=opt.probe_logp(pairs)
    n=len(probes)
    k=min(4,n-1)
    gain=[[ll[(i+1)*n+j]-ll[j] for j in range(n)] for i in range(len(cand))]
    vals=[sum(sorted(z,reverse=True)[:k])/k for z in gain]
    weights=[max(0,x-sum(vals)/len(vals)) for x in vals]
    prop=group(p,[g[c['i']] for c in cand],weights,'proposer',raw=True)
    chosen=sorted(range(len(cand)),key=vals.__getitem__,reverse=True)[:math.ceil(.6*len(cand))]
    state['refs']=[cand[i]['q'] for i in chosen[:2]]
    return prop,[cand[i] for i in chosen]

def play(m,b,e,opt,state,limit):
    p,g,ts=draw(m,b,e,opt,state,'generate')
    detail=dict(screened=len(ts),counts=[t['h'] for t in ts])
    samples=[]
    if m=='sqlm':
        r=[0.]*len(g)
        for t in ts:
            r[t['i']]=float(1<t['h']<8)
        for t in ts[:limit]:samples+=vote_group(t)
        samples+=group(p,g,r,'proposer')
    else:
        if m=='rzero':
            scores=[-1.]*len(g)
            penalties=cluster_share([t['q'] for t in ts])
            for j,t in enumerate(ts):
                a=t['h']/10
                scores[t['i']]=min(a,1-a)-penalties[j]
            prop=group(p,g,scores,'proposer')
        else:
            prop,ts=frontier(e,opt,p,g,ts,state)
        detail['challenger']=opt.train('proposer',prop)
        if m=='rzero':
            _,fresh,ts=draw(m,b,e,opt,state,'regenerate')
            detail.update(regenerated=len(fresh),regenerated_counts=[t['h'] for t in ts])
            ts=[t for t in ts if 3<=t['h']<=7]
        opt.serve()
        if ts:
            rows=e.gen('solver',[t['prompt'] for t in ts[:limit]],8,CAP[b])
            for t,g in zip(ts,rows):
                from contracts import response
                samples+=group(t['prompt'],g,[int((response(b,a['y']) if m=='rzero' else answer(a['y']))==t['vote']) for a in g])
    detail['results']=[dict(q=t['q'],vote=t['vote'],h=t['h']) for t in ts[:limit]]
    return samples,detail
