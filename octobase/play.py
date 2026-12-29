"""Domain adaptations for AZR and Skill-SP. The only seed is the model."""
import json, random
from collections import Counter
from cold import az_prompt, boot_skill, raw_request, schema
from domains import check, decode, task, unpack, join, solve, forward, correct, block, literal
from runtime import CAP,OUT,save
from step import group, normalize

def parse(b,a):
    try:
        check(a['stop']!='length')
        return task(b,decode(b,a['y']))
    except Exception:
        return None

def skill(a):
    try:
        z=unpack(a['y'])
        keys=['name','description','construction','solve','validation']
        check(all(type(z[k])==str and 0<len(z[k].strip())<=600 for k in keys))
        return {k:z[k] for k in keys}
    except Exception:
        return None

def pretty(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'))

def initialize(e,b,m):
    skill_mode=m=='skill'
    prompt=boot_skill(e,b) if skill_mode else az_prompt(e,b)
    found={}
    for j in range(8):
        for a in e.gen('init-'+m+str(j),[prompt],12,768)[0]:
            z=skill(a) if skill_mode else parse(b,a)
            if z:
                found[z['name'].lower() if skill_mode else pretty(z['x'])]=z
        if len(found)>=2:break
    check(found)
    return dict(bank=list(found.values()),step=0,stats={})

def inp(b,i):
    return literal(repr(i)) if b=='crux' else i

def induction(b,t,a,rng):
    try:
        z=unpack(a['y'])
        check(isinstance(z['inputs'],list) and isinstance(z['message'],str) and z['message'].strip())
        pairs={}
        for i in z['inputs'][:12]:
            try:
                i=inp(b,i)
                pairs[pretty(i)]=[i,solve(b,join(b,t['p'],i))]
            except Exception:continue
        pairs=list(pairs.values())
        check(len(pairs)>=2)
        rng.shuffle(pairs)
        return dict(p=t['p'],msg=z['message'][:500],pairs=pairs,public=max(1,len(pairs)//2))
    except Exception:return None

def domain_note(b):
    return {'crux':'Pure Python function with one argument x.', 'knights':'Each name means a knight. Supply a Python Boolean expression string for a missing statement, requiring a unique solution.',
            'erdos':'Simple undirected graph with vertices 0 to n-1. Vary the marked vertex or the full edge list as indicated.', 'omega6':'An integer-valued mathematical task. Vary the marked input only.'}[b]

def ask(e,b,k,t):
    if k=='deduction':return e.chat(forward(b,t['x']))
    fmt={'knights':'Output is the K/N string of identities in speaker order.',
         'crux':'Inputs and outputs are Python literal strings.','erdos':'Output is the requested count or diameter.',
         'omega6':'Output is the requested integer (first coordinate for linear).'}[b]
    if k=='abduction':
        return e.chat(domain_note(b)+' '+fmt+' Infer one input replacing "$" (the argument x for Python) producing the stated output. Return only JSON with field I holding the actual value.\nTemplate: '+pretty(t['p'])+'\nOutput: '+str(t['y']))
    return e.chat(schema(b)+' '+fmt+' Infer the template from examples. '+('Return only JSON with field code containing the full function f(x).' if b=='crux' else 'Return the full JSON task, using the string "$" in the position of the varying input.')+'\nDescription: '+t['msg']+'\nInput/output pairs: '+pretty(t['pairs'][:t['public']]))

def grade(b,k,t,a):
    try:
        s=a['y']
        if k=='deduction':return int(correct(b,t,s))
        if k=='abduction':
            v=inp(b,unpack(s)['I'])
            return int(solve(b,join(b,t['p'],v))==t['y'])
        p=unpack(s)
        if b=='crux':p=p['code']
        return int(all(solve(b,join(b,p,i))==y for i,y in t['pairs']))
    except Exception:return 0

def azr(e,b,state,limit,small=False):
    rng=random.Random(17+state['step'])
    bank=state['bank']
    buf=rng.sample(bank,min(3,len(bank)))
    hist=[t['x'] for t in buf if len(pretty(t['x']))<850]
    jobs=[]
    for k in ['deduction','abduction']:
        jobs.append((k,az_prompt(e,b,hist,k),None))
    for t in buf[:2]:
        jobs.append(('induction',e.chat(domain_note(b)+'\nFor this fixed template, supply a JSON object with inputs (a list of 10 distinct valid replacement values for the "$" slot or actual argument values x for Python) and message (describe what is computed without revealing the template).\nTemplate: '+pretty(t['p'])+'\nOutput only JSON with exactly two keys: inputs and message.'),t))
    props=e.gen('az-propose',[p for k,p,t in jobs],8,768)
    todo=[]; reps=[]; scores={}; kinds=Counter()
    for j,((k,p,seed),rows) in enumerate(zip(jobs,props)):
        choices=[]
        for i,a in enumerate(rows):
            t=induction(b,seed,a,rng) if seed else parse(b,a)
            if t:
                kinds[k]+=1
                choices.append((j,i,k,t))
                if not seed:reps.append(t)
            else:scores[j,i]=-1.
        rng.shuffle(choices)
        todo+=choices[:2] if small else choices
    rng.shuffle(todo)
    todo=todo[:limit]
    learner=[]; results=[]
    if todo:
        ps=[ask(e,b,k,t) for j,i,k,t in todo]
        gs=e.gen('az-solve',ps,8,CAP[b])
        for (j,i,k,t),p,g in zip(todo,ps,gs):
            hits=[grade(b,k,t,a) for a in g]
            h=sum(hits)
            scores[j,i]=1-h/8 if h else 0.
            learner+=group(p,g,hits,'solver-'+k,raw=True)
            results.append(dict(kind=k,h=h,t=t))
    for (j,i),v in scores.items():
        k,p,_=jobs[j]
        learner+=group(p,[props[j][i]],[v],'proposer-'+k,raw=True)
    for role in set(s['role'] for s in learner):
        ss=[s for s in learner if s['role']==role]
        for s,v in zip(ss,normalize([s['adv'] for s in ss])):s['adv']=v
    bank.extend(reps)
    state['bank']=bank[-2048:]
    return learner,dict(valid=dict(kinds),results=results,proposal_scores=list(scores.values()))

def conditions(e,b,state):
    rng=random.Random(17+state['step'])
    lib=state['bank']
    skills=rng.sample(lib,min(2,len(lib)))+[None]
    ps=[e.chat((('Apply this skill to invent the task: '+pretty(s)+'\n') if s else 'Explore freely. ')+raw_request(b)) for s in skills]
    return skills,ps

def skill_round(e,b,state,limit,stage,small=False,switch=None):
    skills,ps=conditions(e,b,state)
    gs=e.gen('skill-'+stage,ps,8,768)
    if switch:switch()
    picked=[]; counts=Counter(); rewards={}; seen=set()
    for j,g in enumerate(gs):
        kept=0
        for i,a in enumerate(g):
            t=parse(b,a)
            if t is None:
                rewards[j,i]=-1.
                continue
            counts[j]+=1
            if (not small or kept<2) and len(picked)<limit:
                picked.append((j,i,t))
                kept+=1
    learner=[]; results=[]
    if picked:
        prompts=[ask(e,b,'deduction',t) for j,i,t in picked]
        rows=e.gen('skill-grade-'+stage,prompts,8,CAP[b])
        for (j,i,t),p,g in zip(picked,prompts,rows):
            hits=[grade(b,'deduction',t,a) for a in g]
            h=sum(hits)
            key=pretty(t['x'])
            rewards[j,i]=.2+.8*2*min(h/8,1-h/8)-.2*(key in seen)
            seen.add(key)
            if stage=='solver':learner+=group(p,g,hits)
            results.append(dict(t=t,h=h,skill=skills[j] and skills[j]['name']))
    if stage=='proposer':
        for j,p in enumerate(ps):
            idx=[i for i in range(8) if (j,i) in rewards]
            learner+=group(p,[gs[j][i] for i in idx],[rewards[j,i] for i in idx],'proposer')
    return learner,dict(results=results,valid=dict(counts),proposal_scores=list(rewards.values()))

def revise(e,b,state,records):
    # The frozen base abstracts skills from free proposals and revises failed skills.
    lib=state['bank']; stats=state['stats']
    for r in records:
        if r['skill']:
            stat=stats.setdefault(r['skill'],[0,0])
            stat[0]+=1
            stat[1]+=int(0<r['h']<8)
    free=[r for r in records if not r['skill']]
    bad=[s for s in lib if stats.get(s['name'],[0,0])[0]>=3 and not stats[s['name']][1]]
    src=[]
    if free:src.append(('Abstract a new skill from these self-generated problems and solver hit counts out of eight: '+pretty(free[:2])[:1900],None))
    if bad:src.append(('Revise this skill that produced no mixed groups: '+pretty(bad[0]),bad[0]))
    if not src:return []
    out=e.gen('revise',[e.chat(p+'\n'+schema(b)+'\nReturn just JSON with nonempty string fields name, description, construction, solve, validation.') for p,_ in src],3,768)
    added=[]
    for (_,old),batch in zip(src,out):
        for a in batch:
            s=skill(a)
            if s and all(s['name'].lower()!=x['name'].lower() for x in lib):
                if old:lib.remove(old)
                lib.append(s)
                added.append(s['name'])
                break
    state['bank']=lib[-64:]
    return added
