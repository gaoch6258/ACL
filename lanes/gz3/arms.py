"""Single-domain ports of GG+exec, G-Zero and CP. No held-out or Direct imports."""
import math, os, random, re, statistics, zlib
from collections import Counter
from runtime import CAP
from step import group
from methods import cluster_share
from propose import TOPIC
from contracts import response, knight_prompt

def instruction(b):
    return TOPIC[b] if b!='knights' else ('Knights and Knaves. Use distinct English first names. Each person is either a truthful knight or a lying knave. Give each statement and ask for the unique identity of every person.')

def solve_prompt(e,b,q,h=''):
    text=q+('\nHint: '+h if h else '')
    if b=='knights':return knight_prompt(text)
    return e.chat(text+'\nGive a concise solution and put only the final answer in '+r'\boxed{...}.')

def quality(q,c,r):
    if not (100<=len(c)<=10000 and len(c)<=2.5*len(r)):return False
    if len(c)>=500 and len(zlib.compress(c.encode(),1))/len(c.encode())<.15:return False
    if len(os.path.commonprefix([c.lstrip(),q.lstrip()]))>=30:return False
    return not c.lstrip().startswith(('Assistant:','AI:','Bot:','User:','Human:'))

def dpo(f,rows):
    # Mean per-token log probabilities as in g_zero/phase3.py. A frozen
    # pre-update adapter is the reference for all four optimizer steps.
    import torch
    from rsi.policy.learner import TrainSample
    f.select('solver')
    f.model.eval()
    pairs=[r for r in rows if r['adv']]
    stats=dict(grad=0.,live=len(pairs),batches=0,kl=0.,norms=[])
    if not pairs:return stats
    samples=[TrainSample(f.tokenizer.encode(r['prompt'],add_special_tokens=False),r['ids'],1.,1.) for r in pairs]
    def logps(batch):
        lp,mask=f._forward(batch)
        return (lp*mask).sum(1)/mask.sum(1)
    @torch.no_grad()
    def means(xs):
        out={}
        for batch in f.batches(xs):out.update(zip(map(id,batch),logps(batch).tolist()))
        return torch.tensor([out[id(x)] for x in xs]).view(-1,2)
    ref=means(samples)
    steps=math.ceil(len(ref)/8)
    for part in range(steps):
        xs=samples[part*16:(part+1)*16]
        if not xs:continue
        ratios=means(xs)-ref[part*8:(part+1)*8]
        # d(-log sigmoid(2*margin))/d log-p, recomputed per microbatch.
        w=2*torch.sigmoid(-2*(ratios[:,0]-ratios[:,1]))/len(ratios)
        weights=dict(zip(map(id,xs),torch.stack([-w,w],dim=1).flatten().tolist()))
        f.opt.zero_grad(set_to_none=True)
        f.model.train()
        for batch in f.batches(xs):
            lp=logps(batch)
            (lp*lp.new_tensor([weights[id(s)] for s in batch])).sum().backward()
            stats['batches']+=1
        f.opt.param_groups[0]['lr']=1e-5*(1.-part/steps)
        norm=torch.nn.utils.clip_grad_norm_(list(f.params.values()),1.,error_if_nonfinite=True).item()
        if norm>0:f.opt.step();f.steps['solver']+=1
        f.opt.zero_grad(set_to_none=True)
        f.model.eval()
        stats['grad']=max(stats['grad'],norm)
        stats['norms'].append(dict(solver=norm))
    if '--smoke' in __import__('sys').argv:
        after=means(samples)-ref
        stats['margin_change']=float((after[:,0]-after[:,1]).mean())
        assert math.isfinite(stats['margin_change'])
    stats['pairs']=len(ref)
    return stats

