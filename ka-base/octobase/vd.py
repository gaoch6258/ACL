"""COLM'26 Vocabulary Dropout, with environment labels only for the final Solver rollouts."""
import time
import ast
import hashlib
import json
import os
import re
from collections import Counter
from functools import lru_cache

import torch
from cold import SPEC
from contracts import identity, names, response
from domains import decode, task, literal, block
from methods import cluster_share
from runtime import CAP
from step import group
import azr_domains_v2 as env
import knight_azr as knights

VOTES = int(os.environ.get("VD_VOTES", "8"))
PAIRED = os.environ.get("VD_PAIRED") == "1"
EARLY = os.environ.get("VD_EARLY") == "1"
if VOTES not in (8, 9, 10) or (PAIRED and (EARLY or VOTES != 10)):
    raise ValueError("VD_VOTES must be 8,9,10. Paired tests require 10 without early stop.")

def accepted(h,n):
    return 3*n <= 10*h <= 7*n

def score(h,n,penalty):
    return max(0., min(h,n-h)/n - penalty)

def mode_count(keys):
    return max(Counter(k for k in keys if k is not None).values(),default=0)

def ballot(e,tag,b,tasks,prompts):
    # Only curriculum selection may short-circuit. Proposer needs exact scores.
    cutoff = 7*VOTES//10 + 1
    partial = EARLY and tag == "regenerate"
    m = cutoff if partial else VOTES
    if not tasks:return [],[],{}
    def draw(label,ps,n):
        answers=e.gen(label,ps,n,CAP[b])
        assert len(answers)==len(ps) and all(len(xs)==n for xs in answers)
        return answers
    vectors=draw("vd-vote-"+tag,prompts,m)
    keys=[[choice(b,t,a) for a in batch] for (_,t),batch in zip(tasks,vectors)]
    if partial:
        more=[i for i,x in enumerate(keys) if mode_count(x)<cutoff]
        if more:
            tail=draw("vd-tail-"+tag,[prompts[i] for i in more],VOTES-m)
            for i,xs in zip(more,tail):
                vectors[i].extend(xs)
                keys[i].extend(choice(b,tasks[i][1],a) for a in xs)
    counts=[mode_count(x) for x in keys]
    paired={}
    if PAIRED:
        for n in (8,9,10):
            select=[accepted(mode_count(x[:n]),n) for x in keys]
            baseline=[accepted(h,10) for h in counts]
            paired[str(n)]=dict(selected=sum(select),overlap=sum(a and b for a,b in zip(select,baseline)),
                changed=sum(a!=b for a,b in zip(select,baseline)))
    return counts,[len(x) for x in keys],dict(paired=paired,
           truncated=sum(a["stop"]=="length" for xs in vectors for a in xs),
           high=sum(10*h>7*VOTES for h in counts),low=sum(10*h<3*VOTES for h in counts),
           hits=sum(hit(b,t,a) for (_,t),xs in zip(tasks,vectors) for a in xs),
           calls=sum(map(len,keys)), parsed=sum(k is not None for row in keys for k in row))
ALPHA = {'4': .85, '8': .75}
FIELDS = dict(knights='A B C D E F G H I J',
              crux='code x def f(x): return',
              erdos='n edges query node triangles diameter components',
              omega6='kind gcd factors rank det linear polygon a b n m colors shift max completions')
FORMAT = ('<question>','</question>',r'\boxed{','}',r'\boxed','<answer>','</answer>',
          *'0123456789', *'{}[](),:"+_-/ *', '\n', '\\n', '":', '","', '":"', '":[', ',"',
          '],[', ']]', ']],', '>{"', '}</', ']}', ']}</', '{"', '"}', '",', '": ', ' "')

@lru_cache(maxsize=8)
def protected(tok, b):
    words = FIELDS[b].split()
    keep = set(tok.all_special_ids) | {128001,128000}
    for text in (*FORMAT, *words, *(' '+w for w in words)):
        keep.update(tok.encode(text, add_special_tokens=False))
    return sorted(keep)

EXAMPLES = {
    'knights': {"A":"not B","B":"A or C","C":"B and not A"},
    'crux': {"code":"def f(x): return sum(x[::2])","x":[3,4,5,1]},
    'erdos': {"n":5,"edges":[[0,1],[1,2],[2,3]],"query":"components"},
    'omega6': {"kind":"gcd","a":84,"b":126},
}

def problem_prompt(e,b):
    # The environment computes the label. A proposal ends with the instance.
    example=json.dumps(EXAMPLES[b],separators=(',',':'))
    tip={'knights':' Use compound expressions; every speaker must be defined. Do not use English sentences.',
         'crux':' Use a short one-line function with a return expression and a matching input.'}.get(b,'')
    return e.chat(
        'Invent one fully specified mathematics problem. '+SPEC[b]+tip+
        ' Put exactly one JSON object between <question> and </question>. '
        'Use double-quoted keys and JSON arrays. Give only the problem instance, with no solution. '
        f'For example: <question>{example}</question>. '
        'Invent a different instance.'
    )+'<question>\n'

def masked_batch(e, b, step, tag, count):
    # One shared mask per rollout batch, deterministically redrawn after each
    # phase and reproducible after resume. V0 computes logits outside CUDA graphs.
    alpha = ALPHA[os.environ['GB_Q23']]
    seed = 17 + step * 2 + int(tag == 'regenerate')
    keep = torch.rand(len(e.tok), generator=torch.Generator().manual_seed(seed)) < alpha
    keep[protected(e.tok, b)] = True
    mask = None
    calls = 0
    def constrain(_module, _args, logits):
        nonlocal mask, calls
        if mask is None:
            width = logits.shape[-1]
            allowed = torch.zeros(width, dtype=torch.bool)
            allowed[:len(keep)] = keep[:width]
            mask = ~allowed.to(logits.device)
        calls += 1
        return logits.masked_fill_(mask, -torch.inf)

    prompt = problem_prompt(e,b)
    hook = e.net.logits_processor.register_forward_hook(constrain)
    try:
        samples = e.gen(tag, [prompt]*count, 1, 768)
    finally:
        hook.remove()
    batch = [g[0] for g in samples]
    allowed_ids = keep.tolist()
    if not calls or any(not allowed_ids[i] for g in batch for i in g['ids']):
        raise RuntimeError('VD mask not applied by the V0 engine')
    return prompt, batch, dict(seed=seed, alpha=alpha, kept=int(keep.sum()), calls=calls,
                              digest=hashlib.sha256(keep.numpy().tobytes()).hexdigest()[:16])

def parse(b, a):
    raw, sep, _ = a['y'].partition('</question>')
    if not sep or a['stop']=='length':
        return None
    try:
        x = decode(b, raw.strip().removeprefix('<question>').strip())
        if b in ('crux','knights') and x==decode(b,json.dumps(EXAMPLES[b])):
            return None
        if b != 'knights':
            f = env.family(b, x)
            if f not in env.FAMILIES[b]:
                return None
            env.shape(b,x,f)
        if len(json.dumps(x)) > (800 if b=='knights' else 1800):
            return None
        return task(b,x)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, SyntaxError,
            AttributeError, RecursionError, TimeoutError):
        return None

def choice(b, t, a):
    if a['stop']=='length': return None
    s = a['y']
    try:
        if b=='knights':
            return identity(s,list(names(t['x']).values())) or None
        if b=='omega6':
            val = response(b,s)
            return int(val) if val else None
        found = re.findall(r'<answer>(.*?)</answer>',s,re.S)
        if len(found)!=1: return None
        value = found[0].strip()
        if b=='erdos': return int(value)
        if value.startswith('```python'): value=block(value,'python').strip()
        return env.typed(ast.literal_eval(literal(value.strip('`').strip())))
    except (ValueError, TypeError, SyntaxError, ArithmeticError, IndexError, RecursionError):
        return None

def ask(e,b,t):
    if b=='knights':
        return knights.ask(e,'deduction',t)
    if b in ('crux','erdos'):
        from domains import forward
        question=forward(b,t['x'])
        if b=='crux':
            question=question.replace('Trace the function step by step, then give','Give',1)
        return e.chat(question+' Return only the final value and close </answer>.')+'<answer>'
    return env.ask(e,b,'deduction',t)

def hit(b,t,a):
    reward = knights.reward('deduction',t,a) if b=='knights' else env.reward(b,'deduction',t,a)
    return int(reward == 1.)

def phase(e,f,b,step,tag,count):
    f.serve('proposer')
    p, samples, mask = masked_batch(e,b,step,tag,count)
    start=time.monotonic()
    tasks = [(i,t) for i,a in enumerate(samples) if (t:=parse(b,a))]
    verification=time.monotonic()-start
    f.serve()
    from ka01 import allow
    mix={};drop=[]
    keep=[]
    for i,t in tasks[:e.left]:
        if allow(mix,tag,t):keep.append((i,t))
        else:drop.append(i)
    tasks=keep
    e.left-=len(tasks)
    prompts = [ask(e,b,t) for _,t in tasks]
    counts,draws,stats=ballot(e,tag,b,tasks,prompts)
    valid=[(i,t,sp,h) for (i,t),sp,h in zip(tasks,prompts,counts)]
    log = dict(ka01=mix,quota_drop=drop,mask=mask, proposals=[a['y'] for a in samples], valid=len(tasks),
               draws=draws, ballot=stats, verification=verification,
               votes=[(i,h) for i,t,sp,h in valid])
    return p,samples,valid,log

def vd(e,f,b,st,limit):
    # Independent challenger batch, then a fresh curriculum from the updated policy.
    p, samples, valid, first = phase(e,f,b,st['step'],'generate',16)
    penalties = cluster_share([json.dumps(t['x'],sort_keys=True) for _,t,_,_ in valid])
    scores = [-1.]*len(samples)
    for j,(i,t,_,h) in enumerate(valid):
        scores[i] = score(h,VOTES,penalties[j])
    ix=[i for i in range(len(samples)) if i not in first['quota_drop']]
    update = f.train('proposer',group(p,[samples[i] for i in ix],[scores[i] for i in ix],'proposer'))
    _,_,pool,second = phase(e,f,b,st['step'],'regenerate',32)
    selected = [z for z in pool if accepted(z[3],VOTES)][:min(limit,e.left)]
    from ka01 import allow
    ledger=st.setdefault('ka01_solver',{})
    selected=[z for z in selected if allow(ledger,'solver',z[1])]
    second['ka01'].update(ledger)
    gs = e.gen('solver',[z[2] for z in selected],8,CAP[b]) if selected else []
    rows,results = [],[]
    for (i,t,sp,h),answers in zip(selected,gs):
        rs = [hit(b,t,a) for a in answers]
        rows += group(sp,answers,rs)
        results.append(dict(t=t,h=sum(rs),consensus=h,proposal=i))
    return rows,dict(results=results,challenger=update,proposal_scores=scores,
                     proposer=first,curriculum=second,labels='environment')
