"""COLM'26 Vocabulary Dropout, with environment labels only for the final Solver rollouts."""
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

VOTES = 10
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
    keep = set(tok.all_special_ids) | {151643,151645}
    for text in (*FORMAT, *words, *(' '+w for w in words)):
        keep.update(tok.encode(text, add_special_tokens=False))
    return sorted(keep)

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

    prompt = e.chat('Invent one new challenging but solvable problem. '+SPEC[b]+
                    ' Choose the complete instance yourself. Inside <question> write only the complete JSON object. '
                    'Close with </question>, then give your own answer in \\boxed{...}.')+'<question>\n'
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
    raw, sep, answer = a['y'].partition('</question>')
    if not sep or a['stop']=='length' or not re.search(r'\\boxed\{.+\}',answer,re.S):
        return None
    try:
        x = decode(b, raw.strip().removeprefix('<question>').strip())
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
    return knights.ask(e,'deduction',t) if b=='knights' else env.ask(e,b,'deduction',t)

def hit(b,t,a):
    reward = knights.reward('deduction',t,a) if b=='knights' else env.reward(b,'deduction',t,a)
    return int(reward == 1.)

def phase(e,f,b,step,tag,count):
    f.serve('proposer')
    p, samples, mask = masked_batch(e,b,step,tag,count)
    tasks = [(i,t) for i,a in enumerate(samples) if (t:=parse(b,a))]
    f.serve()
    prompts = [ask(e,b,t) for _,t in tasks]
    votes = e.gen('vd-vote-'+tag,prompts,VOTES,CAP[b]) if tasks else []
    valid = []
    for (i,t),sp,answers in zip(tasks,prompts,votes):
        counts = Counter(v for a in answers if (v:=choice(b,t,a)) is not None)
        valid.append((i,t,sp,max(counts.values(),default=0)))
    log = dict(mask=mask, proposals=[a['y'] for a in samples], valid=len(tasks),
               votes=[(i,h) for i,t,sp,h in valid])
    return p,samples,valid,log

def vd(e,f,b,st,limit):
    # Independent challenger batch, then a fresh curriculum from the updated policy.
    p, samples, valid, first = phase(e,f,b,st['step'],'generate',16)
    penalties = cluster_share([json.dumps(t['x'],sort_keys=True) for _,t,_,_ in valid])
    scores = [-1.]*len(samples)
    for j,(i,t,_,h) in enumerate(valid):
        scores[i] = min(h,VOTES-h)/VOTES - penalties[j]
    update = f.train('proposer',group(p,samples,scores,'proposer'))
    _,_,pool,second = phase(e,f,b,st['step'],'regenerate',32)
    selected = [z for z in pool if 3<=z[3]<=7][:limit]
    gs = e.gen('solver',[z[2] for z in selected],8,CAP[b]) if selected else []
    rows,results = [],[]
    for (i,t,sp,h),answers in zip(selected,gs):
        rs = [hit(b,t,a) for a in answers]
        rows += group(sp,answers,rs)
        results.append(dict(t=t,h=sum(rs),consensus=h,proposal=i))
    return rows,dict(results=results,challenger=update,proposal_scores=scores,
                     proposer=first,curriculum=second,labels='environment')
