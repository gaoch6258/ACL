"""Training-only surface for Knights. No changes to the evaluation panel."""
from contracts import identity, right, names, puzzle, knight_prompt
from domains import logic, check, join, knights
from play import pretty
import json,random,re
from runtime import save,OUT

def request(e,k,t):
    if k=='deduction':return knight_prompt(puzzle(t['x']))
    letters=', '.join(t['p'])
    rules=('Each speaker is a Boolean variable. Each variable must equal its own expression. '
           'K means True and N means False. Operators: not, and, or, ==, !=. Speakers in order: '+letters+'.\n')
    if k=='abduction':
        target=', '.join(f'{a}={v}' for a,v in zip(t['p'],t['y']))
        q=('Find a single Boolean expression to replace "$". The only solution must be '+target+
           '.\nEquations: '+pretty(t['p'])+'\nOutput just the expression, then finish with </answer>.')
        start=''
    else:
        q=describe(t)
        start='{"A":"'
    return 'Problem: '+rules+q+'\nAnswer:\n<answer>'+start

def strict_object(pairs):
    check(len(pairs)==len(dict(pairs)))
    return dict(pairs)

def score(k,t,a):
    if a['stop']=='length':return -1.
    s=a['y'].strip()
    try:
        if k=='deduction':
            expected=list(names(t['x']).values())
            rows=re.fullmatch(r'(.*?)</answer>',s,re.S)
            check(rows)
            lines=('(1) '+rows[1]).strip().splitlines()
            entries=[re.fullmatch(r'\s*\((\d+)\)\s*([A-Za-z]+) is a (?:knight|knave)\.?\s*',v) for v in lines]
            check(len(entries)==len(expected) and all(entries))
            check(sorted(z[2] for z in entries)==sorted(expected))
            check(identity(a['y'],expected))
            return 1. if right(t,a['y']) else -.5
        check(s.endswith('</answer>') and s.count('</answer>')==1 and '<answer>' not in s)
        text=s[:-len('</answer>')].strip()
        if k=='abduction':
            logic(text,list(t['p']))
        else:
            template=json.loads('{"A":"'+a['y'].rstrip()[:-len('</answer>')],object_pairs_hook=strict_object)
            check(type(template)==dict and list(template)==list(t['p']))
            check(list(template.values()).count('$')==1)
            for expr in template.values():
                if expr!='$':logic(expr,list(template))
    except Exception:return -1.
    try:
        if k=='abduction':ok=knights(join('knights',t['p'],text))==t['y']
        else:ok=all(knights(join('knights',template,i))==y for i,y in t['pairs'])
    except Exception:ok=False
    return 1. if ok else -.5

def cold_start(e,propose,validate):
    rng=random.Random(17)
    found={}
    for j in range(6):
        prompts=[]
        for count in [2,3,4,5]:
            text=('Write a Knights and Knaves puzzle as one JSON object. The keys are '+
                  ', '.join('ABCDE'[:count])+' in this order. Each value is a Python Boolean expression string '
                  'using those variables, not, and, or, == and !=. Each key must equal the truth of its expression. '
                  'Use different formulas and ensure exactly one consistent assignment. No commentary.')
            prompts.append(e.chat(text)+'{"A":"')
        for rows in e.gen('init-azr'+str(j),prompts,8,768):
            for a in rows:
                t,_=validate(dict(a,y='{"A":"'+a['y']),rng)
                if t:found[pretty(t['x'])]=t
        if len(found)>=20 and len(set(len(t['x']) for t in found.values()))>=2:break
    seeds=list(found.values())
    check(len(seeds)>=4)
    pool={}
    for batch in range(3):
        draws=rng.sample(seeds,min(16,len(seeds)))
        prompts=[propose(e,'induction',seed=t) for t in draws]
        for seed,rows in zip(draws,e.gen('init-induction'+str(batch),prompts,2,768)):
            for a in rows:
                t,_=validate(a,rng,seed)
                if t:pool[pretty(t['p'])]=t
        if len(pool)>=8:break
    print('SEEDS',len(found),len(pool),flush=True)
    save(OUT/'model-seeds.json',dict(forward=seeds,induction=list(pool.values())))
    return dict(step=0,revision=2,pools=dict(deduction=seeds,abduction=seeds.copy(),induction=list(pool.values())))

"""Training-only prompt. Do not disclose any expression, hidden pair or checked answer."""
def describe(t):
    keys=list(t['p'])
    slot,=[k for k in keys if t['p'][k]=='$']
    examples=[]
    for value,bits in t['pairs'][:t['public']]:
        assert len(bits)==len(keys) and set(bits)<=set('KN')
        state=', '.join(f'{k}={v=="K"}' for k,v in zip(keys,bits))
        examples.append(f'{slot} says ({value}) -> {state}')
    return (
        'Reconstruct the fixed statements of a Knights and Knaves puzzle. '
        f'Only {slot} changes statements. In your JSON its value must be the literal string "$". '
        'Every other value is a fixed Python Boolean expression. For every example the equations must '
        'have exactly the shown solution. Find one rule that also works on unseen inputs.\n'
        'Author description: '+t['msg']+'\nObserved examples:\n'+'\n'.join(examples)+
        '\nOutput one JSON object. Key order: '+', '.join(keys)+'. '
        'Use speaker names directly as Boolean variables. Use only not, and, or, ==, !=, parentheses, True or False. '
        'No K/N, digits or assignments inside expressions. Do not use $ inside a formula. '
        'Example of syntax only for other speakers: {"X":"not Y","Y":"$"}</answer>\n'
        f'The changing speaker is {slot}. Finish the JSON and close with }}</answer>.')
