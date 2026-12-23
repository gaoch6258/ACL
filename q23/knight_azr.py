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
                '\nDesign a reconstruction problem. Give 10 different Boolean expression strings '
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

def initialize(e, b, m):
    assert (b,m) == (B,'azr')
    rng = random.Random(17)
    found = {}
    for j in range(8):
        prompts=[propose(e, ROLES[j%2])]
        cold=e.gen('init-azr'+str(j),prompts,32,768)[0]
        save(OUT/f'cold-{j}.json',[a['y'] for a in cold])
        for a in cold:
            t, _ = validate(a,rng)
            if t:
                found[pretty(t['x'])] = t
        if len(found) >= 32:
            break
    check(found)
    print('SEEDS', len(found), flush=True)
    save(OUT/'model-seeds.json', list(found.values()))
    return dict(step=0, revision=2, pools={k:list(found.values()) for k in ROLES[:2]} | {'induction':[]})

def ask(e,k,t):
    if k == 'deduction':
        from contracts import puzzle,knight_prompt
        return knight_prompt(puzzle(t['x']))
    elif k == 'abduction':
        body = (RULES + 'Fill "$" with one statement so that the unique solution matches the target. '
                + EXPRS + ' Put only the raw Boolean expression in <answer> (no JSON).\nTemplate: '
                + pretty(t['p']) + '\nTarget in speaker order (K knight, N knave): ' + t['y'])
    else:
        body = (RULES + 'Infer the template. ' + SPEC[B] +
                ' Replace one statement with "$" for the input. Put the template JSON inside <answer>. '
                'Outputs in speaker order use K for knight and N for knave.\nDescription: ' + t['msg']
                + '\nInput/output examples: ' + pretty(t['pairs'][:t['public']]))
    return e.chat(body+'\nPlace only the final value in <answer>...</answer>.')

def reward(k,t,a):
    s = a['y']
    if a['stop']=='length':return -1.
    if k=='deduction':
        from contracts import right,identity
        if not identity(s):return -1.
        return 1. if right(t,s) else -.5
    m=re.findall(r'<answer>(.+?)</answer>',s,re.S)
    if len(m)!=1 or not m[0].strip():return -1.
    ans=m[0].strip()
    try:
        if k=='abduction':
            logic(ans, list(t['p']))
            hit = knights(join(B,t['p'],ans))==t['y']
        else:
            p = unpack(ans)
            hit = all(knights(join(B,p,i))==y for i,y in t['pairs'])
    except Exception:
        hit = False
    return 1. if hit else -.5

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
                refs = rng.sample(pools[k], min(6,len(pools[k])))
                jobs.append((k,propose(e,k,refs),None))
    props = e.gen('az-propose',[p for _,p,_ in jobs],1,768)
    scores, todo, fresh, replay = {}, [], Counter(), Counter()
    add = {k:[] for k in ROLES}
    for j, ((k,p,seed),(a,)) in enumerate(zip(jobs,props)):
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
    todo = todo[:limit]
    ps = [ask(e,k,t) for j,k,t in todo]
    gs = e.gen('az-solve',ps,8,CAP[b]) if ps else []
    learner, results, examples, signals = [], [], {}, {}
    for (j,k,t),p,g in zip(todo,ps,gs):
        rs = [reward(k,t,a) for a in g]
        h = rs.count(1.)
        if j is None:
            replay[k]+=1
        else:
            scores[j] = 1-h/8 if h else 0.
        learner += group(p,g,rs,'solver-'+k,raw=True)
        results.append(dict(kind=k,h=h,t=t,replayed=j is None,malformed=rs.count(-1.)))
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
    return learner,dict(valid=dict(fresh),replay=dict(replay),results=results,
                        proposal_scores=list(scores.values()),signals=signals,examples=examples)

if __name__=='__main__':
    import online
    assert OUT.name=='gb22-azr-knights-v2-s17'
    online.initialize,online.azr = initialize,azr
    online.main('azr',B)
