"""AZR on Knights, revision 2. Use only model-authored examples, no external generator."""
import random
import re
from collections import Counter
from cold import SPEC
from domains import check, correct, forward, join, knights, logic, task, unpack
from play import induction, pretty
from runtime import CAP, OUT, save
from step import group, normalize

B = 'knights'
ROLES = ('deduction', 'abduction', 'induction')
RULES = 'Knights always tell the truth and knaves always lie. A name in an expression means that person is a knight. '
EXPRS = 'Use only speaker names, parentheses, not, and, or, == and !=.'
LIMIT = 16384

def propose(e, role, refs=(), seed=None):
    if role == 'induction':
        text = (RULES + 'Template: ' + pretty(seed['p']) +
                '\nDesign a reconstruction problem. Give 4 to 10 different Boolean expression strings '
                'for the "$" statement, each yielding unique identities. ' + EXPRS +
                ' Also describe how the puzzle maps statements to identities without giving the template. '
                'Return just JSON with keys "inputs" (list of strings) and "message" (description).')
    else:
        goal = ('infer all identities' if role == 'deduction' else
                'reconstruct a missing statement given all identities')
        text = ('Create a Boolean system with exactly one fixed point. This is a Knights and Knaves puzzle to '+goal+'. '
                'Use the first 2 to 10 capital letters as Boolean variables, one per speaker. '
                'Write COMPOUND formulas. Every statement should combine at least two different variables via and, or, == or !=. Include negations. '
                'Single-variable claims alone can never determine a unique assignment. '
                'Each variable must equal the truth value of its own formula. True means knight and False means knave. '
                'Output only a JSON object mapping A, B, C and so on in order to Python Boolean expression strings. '
                'No solution, explanation or assignment operator. '+EXPRS)
        if refs:
            text += '\nEarlier puzzles. Create a different one.\n' + '\n'.join(pretty(x['x']) for x in refs)
    if role!='induction':
        return e.chat(text+'\nRespond with only a compact JSON object, starting with A.')+'{"A":"'
    return e.chat(text)

def validate(a, rng, seed=None):
    try:
        check(a['stop'] != 'length')
        obj = unpack(a['y'])
        check(type(obj) is dict)
        if seed:
            check(type(obj.get('inputs')) is list and type(obj.get('message')) is str)
    except Exception:
        return None, -1.
    try:
        if seed:
            t = induction(B, seed, a, rng)
            check(t and len(pretty(t['pairs'][:t['public']])) <= 2400)
        else:
            check(len(pretty(obj)) <= 800)
            t = task(B, obj)
            hole = rng.choice(list(obj))
            t.update(p=dict(obj, **{hole:'$'}), i=obj[hole])
        return t, None
    except Exception:
        return None, -.5

from knights import cold_start, request as ask, score as reward
def initialize(e,b,m):
    return cold_start(e,propose,validate)

def azr(e,b,state,limit):
    assert b==B and state['revision']==2
    rng = random.Random(17+state['step'])
    pools = state['pools']
    jobs = []
    for k in ROLES:
        for _ in range(8):
            if k=='induction':
                seed = rng.choice(pools[rng.choice(ROLES[:2])])
                jobs.append((k,propose(e,k,seed=seed),seed))
            else:
                refs = rng.sample(pools[k], min(3,len(pools[k])))
                jobs.append((k,propose(e,k,refs),None))
    props = e.gen('az-propose',[p for _,p,_ in jobs],1,768)
    scores, todo, fresh, replay = {}, [], Counter(), Counter()
    add = {k:[] for k in ROLES}
    for j, ((k,p,seed),(a,)) in enumerate(zip(jobs,props)):
        if k!='induction':a=dict(a,y='{"A":"'+a['y'])
        t, bad = validate(a,rng,seed)
        if t:
            add[k].append(t)
            todo.append((j,k,t))
            fresh[k]+=1
        else:
            scores[j] = bad
    # max_new: current valid proposals first. No credit to a rejected proposal for a replay.
    for k in ROLES:
        for t in rng.sample(pools[k],min(len(pools[k]),8-fresh[k])):
            todo.append((None,k,t))
    rng.shuffle(todo)
    from azr_domains_v2 import fit_queries
    todo = fit_queries(todo[:limit],state.get('query_left',30000))
    from ka01 import allow
    mix={}
    todo=[z for z in todo if allow(mix,'solver',z[2])]
    fresh=Counter(k for j,k,t in todo if j is not None)
    add={k:[t for j,role,t in todo if j is not None and role==k] for k in ROLES}
    ps = [ask(e,k,t) for j,k,t in todo]
    from azr_domains_v2 import learnability
    fresh_ids=[i for i,x in enumerate(todo) if x[0] is not None]
    estimates=e.gen('az-estimate',[ps[i] for i in fresh_ids],8,CAP[b]) if fresh_ids else []
    assert len(estimates)==len(fresh_ids)
    by_index=dict(zip(fresh_ids,estimates))
    gs = e.gen('az-solve',ps,1,CAP[b]) if ps else []
    learner, results, examples, signals = [], [], {}, {}
    for i,((j,k,t),p,g) in enumerate(zip(todo,ps,gs)):
        rs = [reward(k,t,a) for a in g]
        h = sum(reward(k,t,a)==1 for a in by_index.get(i,()))
        if j is None:
            replay[k]+=1
        else:
            scores[j] = learnability(h)
        learner += group(p,g,rs,'solver-'+k,raw=True)
        results.append(dict(kind=k,h=h,t=t,train_hit=int(rs[0]==1),estimated=j is not None,replayed=j is None,malformed=rs.count(-1.)))
        examples.setdefault(k,dict(problem=t,completion=g[0]['y'],reward=rs[0]))
    for j,v in scores.items():
        k,p,_ = jobs[j]
        learner += group(p,props[j],[v],'proposer-'+k,raw=True)
    for role in sorted(set(s['role'] for s in learner)):
        rows = [s for s in learner if s['role']==role]
        values = [s['adv'] for s in rows]
        signals[role] = dict(n=len(rows),positive=sum(v>0 for v in values),variation=len(set(values))>1)
        for s,v in zip(rows,normalize(values)):
            s['adv'] = v
    for k in ROLES:
        pools[k] = (pools[k]+add[k])[-LIMIT:]
    print('AZR_ROLES', dict(fresh), dict(replay), signals, flush=True)
    return learner,dict(ka01=mix,valid=dict(fresh),replay=dict(replay),results=results,
                        proposal_scores=list(scores.values()),signals=signals,examples=examples)

if __name__=='__main__':
    import online
    assert OUT.name=='gb22-azr-knights-v2-s17'
    online.initialize,online.azr = initialize,azr
    online.main('azr',B)
