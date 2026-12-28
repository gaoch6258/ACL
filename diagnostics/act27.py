"""Standalone fixed-partner evaluation. Never import this into a training process."""
import copy
from contextlib import contextmanager
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import native_cycle as nc
import scale_proposals as prop
from rsi.train.local_ckpt import sha


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_replay(first, second):
    """Keep strict equality, locate drift without printing samples or prompts."""
    if digest(first)==digest(second):
        return
    def diff(x,y,path):
        if isinstance(x,dict) and isinstance(y,dict):
            for k in x:
                if k not in y or digest(x[k])!=digest(y[k]):
                    # Never log keys drawn from generated text.
                    label=k if k.isidentifier() and len(k)<32 and path!='root.stats.reasons' else 'entry'
                    return diff(x[k],y.get(k),path+'.'+label)
        if isinstance(x,(list,tuple)) and isinstance(y,(list,tuple)):
            for i,(a,b) in enumerate(zip(x,y)):
                if digest(a)!=digest(b):
                    return diff(a,b,f'{path}[{i}]')
        return path
    changed=[k for k in first if k not in second or digest(first[k])!=digest(second[k])]
    stage='none'
    for a,b in zip(first.get('audit',[]),second.get('audit',[])):
        if a!=b:
            stage=f"{a[0]} seed={a[1]} drift="+('input' if a[:3]!=b[:3] else 'output')
            break
    raise AssertionError(f"non-reproducible diagnostic: {changed} {diff(first,second,'root')} {stage}")


class PositionNoise:
    """Position-indexed logits processor for a diagnostic categorical draw.

    logit / T - log(Exp(1)) has argmax distributed as softmax(logit/T).
    A private generator per position makes request ordering irrelevant.
    """
    def __init__(self,seed,temperature):
        assert 0 < seed < 2**31 and temperature>0
        self.seed=seed
        self.temperature=temperature

    def position_seed(self,offset):
        assert 0<=offset<4096
        # One disjoint 4096-token range per request in the CUDA seed space.
        return (self.seed << 12) | offset

    def __call__(self,output_ids,scores):
        import torch
        assert len(output_ids)<4096
        gen=torch.Generator(device=scores.device)
        gen.manual_seed(self.position_seed(len(output_ids)))
        exp=torch.empty_like(scores,dtype=torch.float32).exponential_(generator=gen)
        return scores.float().div(self.temperature).sub_(exp.clamp_min_(1.e-30).log_())


@contextmanager
def reference_drop(policy,seed,channels):
    """Apply the exact E3 token mask on the PEFT model's output head."""
    import explore
    import torch
    tok=policy.tokenizer
    keep=torch.rand(len(tok),generator=torch.Generator().manual_seed(seed)) < .85
    keep[explore.protect(tok)]=True
    assert getattr(policy,'blocked',None) is None
    allow=torch.zeros(policy.learner._head.weight.shape[0],dtype=torch.bool)
    k=min(len(allow),len(keep))
    allow[:k]=keep[:k]
    policy.blocked=(~allow).to(policy.learner._head.weight.device)
    policy.mask_steps=0
    try:
        yield keep.tolist()
    finally:
        policy.blocked=None
    assert policy.mask_steps>0
    channels['vd_calls']+=policy.mask_steps
    channels['vd_batches']+=1
    channels['vd_mask_'+str(seed)]=int(hashlib.sha256(keep.numpy().tobytes()).hexdigest()[:12],16)


def reference_draw(policy,gens):
    """Offline reference only. Use the existing, frozen PEFT actors directly."""
    import torch
    from transformers import GenerationConfig
    assert 0<len(gens)<=24
    tok=policy.tokenizer
    model=policy.learner.model
    eos=[151645,151643]
    pad=tok.pad_token_id
    tokens=[list(policy.encode(g.prompt)) for g in gens]
    width=max(map(len,tokens))
    cfg=gens[0]
    stop=cfg.prompt.endswith("<answer>\n(1)")
    assert all(g.n==1 and not g.greedy and g.max_tokens==cfg.max_tokens and
               g.choice==cfg.choice and g.prompt.endswith("<answer>\n(1)")==stop
               for g in gens)
    limit=cfg.choice.length if cfg.choice else cfg.max_tokens
    assert width+limit<=4096
    ids=torch.tensor([[pad]*(width-len(x))+x for x in tokens],device='cuda')
    mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in tokens],device='cuda')
    allowed=policy.allowed(cfg.choice) if cfg.choice else None
    streams=[PositionNoise(g.sample_seed,g.temperature) for g in gens]
    def sample(input_ids,scores):
        # Keep logits and the position-indexed random variates in float32.
        steps=input_ids.shape[1]-width
        out=torch.stack([stream(range(steps),row) for stream,row in zip(streams,scores,strict=True)])
        if getattr(policy,'blocked',None) is not None:
            out.masked_fill_(policy.blocked,-torch.inf)
            policy.mask_steps+=1
        if allowed:
            small=out[:,allowed]
            out.fill_(-torch.inf)
            out[:,allowed]=small
        return out
    options=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=limit,
        pad_token_id=pad,eos_token_id=eos,use_cache=True,
        stop_strings=['</answer>'] if stop else None)
    with torch.inference_mode():
        y=model.generate(input_ids=ids,attention_mask=mask,generation_config=options,
                         logits_processor=[sample],**({'tokenizer':tok} if stop else {}))
    for seq in y[:,width:].tolist():
        trimmed=[]
        for t in seq:
            if t==pad and t not in eos:
                break
            trimmed.append(t)
            if t in eos:
                break
        text=policy.decode(trimmed)
        done=(trimmed and trimmed[-1] in eos) or (stop and '</answer>' in text)
        assert trimmed and (not allowed or (len(trimmed)==limit and all(t in allowed for t in trimmed)))
        yield [(trimmed,text,not done and len(trimmed)==limit)]


def seeded_children(generate, batch):
    """Keep each logical draw in its own native RNG stream.

    Slots in a block occupy < 10,000 seeds, panels cover 16 consecutive
    blocks. Reserve a million between children, retaining child zero's seed.
    Never ask the V0 scheduler to fork an n-way request during this audit.
    """
    flat=[]
    for g in batch:
        assert 0 < g.n <= 16 and g.sample_seed is not None
        flat.extend(replace(g,n=1,sample_seed=g.sample_seed+1000000*j)
                    for j in range(g.n))
    assert len({g.sample_seed for g in flat})==len(flat)
    out=[]
    for start in range(0,len(flat),CAP):
        part=flat[start:start+CAP]
        for req,items in zip(part,generate(part),strict=True):
            assert len(items)==1
            out.append(items[0])
    offset=0
    for g in batch:
        yield out[offset:offset+g.n]
        offset+=g.n


class Captured(Exception):
    pass


def block(policy, env, comm, select, memory, r, early=None, capture=False, trace_sink=None,feedback=False,train=None,memo=None):
    """Three matrices per block. Replay each with the very same frozen prefix memory."""
    generate = policy.generate
    if getattr(policy,'offline_reference',False):
        generate=lambda gens: reference_draw(policy,gens)
    request = prop.request
    edits, control, tokens, cut, filled = [], [], Counter(), Counter(), Counter()
    seed = 10000*r
    assert 100000 <= r < 200000
    origins=[]
    traces=[]
    audit=[] if trace_sink is None else trace_sink
    stage = 0
    solves = 0

    def fill(p,e,mode,band,agent,bs,reasons,stats,sampler,mask_seed):
        nonlocal stage
        stage += 1
        assert (agent,len(bs)) == ((0,3) if stage==1 else (1,3) if stage==2 else (1,16))
        slots = {id(b):i for i,b in enumerate(bs)}
        attempts = Counter()

        def seeded(p,b,*args):
            idx = slots[id(b)]
            g = request(p,b,*args)
            attempts[idx] += 1
            assert attempts[idx] <= 12
            return replace(g,sample_seed=seed+1000*stage+16*idx+attempts[idx])

        def run(group):
            prop.fill(p,e,mode,band,agent,group,reasons,stats,sampler,mask_seed)
            for b in group:
                for t in b['items']:
                    if t['attempt']>=2:
                        filled['A' if stage==1 else 'draft' if stage==2 else 'self' if not b['prior'] else 'inspired']+=1

        with patch.object(prop,'request',seeded):
            if stage <= 2:
                run(bs)
                if stage==1:
                    refs=digest([b['refs'] for b in bs])
                    if capture:
                        raise Captured(([b['items'] for b in bs],refs,dict(tokens),dict(cut),dict(filled)))
                    if early is not None:
                        proposals,reference,used,trunc,fallback=early
                        assert refs==reference
                        tokens.update(used)
                        cut.update(trunc)
                        filled.update(fallback)
                        rng=random.Random(f'mix-{r}')
                        for k,b in enumerate(bs):
                            pools=[copy.deepcopy(proposals[k]),b['items']]
                            picks=[rng.sample(x,2) for x in pools]
                            labels=[0,0,1,1]
                            rng.shuffle(labels)
                            b['items']=[picks[i].pop() for i in labels]
                            origins.append(labels)
            else:
                # Keep control generation and retry batches independent of the A condition.
                ctrl=[not b['prior'] for b in bs]
                assert sum(ctrl)==4
                edits.append(ctrl)
                for value in [True,False]:
                    run([b for b,is_self in zip(bs,ctrl) if is_self==value])

    def draw(req):
        nonlocal solves
        if req[0].sample_seed is not None:
            assert all(g.sample_seed is not None for g in req)
            parts=[list(range(len(req)))]
            role='proposals'
        else:
            role='C' if solves else 'B'
            assert len(req)==(16 if solves else 12)
            req=[replace(g,sample_seed=seed+6000+100*solves+i) for i,g in enumerate(req)]
            parts=([[i for i,v in enumerate(edits[solves-1]) if v==x] for x in [True,False]]
                   if solves else [list(range(12))])
            solves+=1
        out=[None]*len(req)
        for indices in parts:
            # Reset ancillary RNG streams per independently seeded request batch.
            # No change to per-prompt seeds, n, ordering or U24 budget.
            batch=[req[i] for i in indices]
            if getattr(policy.backend,'native',False):
                import torch
                import numpy as np
                key=batch[0].sample_seed
                random.seed(key)
                np.random.seed(key)
                torch.manual_seed(key)
            # Same B/C, checkpoint, seed panel, and ordered batch including padding
            # neighbours. Do not reuse proposals or use a cross-panel cache.
            execute=generate
            if memo is not None and role in ('B','C'):
                assert policy.offline_reference and getattr(policy,'blocked',None) is None
                def execute(gens):
                    return memo.draw(role,gens,generate)
            for i,ans in zip(indices,seeded_children(execute,batch),strict=True):
                audit.append((role+str(stage),req[i].sample_seed,digest(req[i].prompt),
                              digest([[x[0],x[2]] for x in ans])))
                out[i]=ans
                traces.append(digest([req[i].sample_seed,req[i].prompt,[x[0] for x in ans]]))
                tokens[role]+=sum(len(x[0]) for x in ans)
                cut[role]+=sum(x[2] for x in ans)
                if role=='C' and indices==parts[0]:
                    control.append((req[i].prompt,[x[0] for x in ans]))
        if getattr(policy,'offline_reference',False):
            print('REFERENCE_DRAW',r,role,stage,len(req),flush=True)
        return out

    with patch.object(nc,'fill',fill),patch.object(policy,'generate',draw):
        try:
            samples,z=nc.cycle(policy,env,comm,r,select,60,copy.deepcopy(memory),'H5' if feedback else 'H1')
            if train is not None:train.extend(samples[2])
        except Captured as event:
            assert capture
            return event.args[0]
    assert stage==5 and solves==4 and len(control)==12
    matrices=[]
    for k in range(3):
        a,=[s['items'] for s in z['sets'] if s['chain']==k and s['role']=='inspire']
        t,s=mean(x['treated'] for x in a),mean(x['control'] for x in a)
        result=dict(T=t,S=s,I=t-s)
        if origins:
            by_origin=[[],[]]
            rows=sorted([b for b in z['sets'] if b['chain']==k and b['role']=='problem'],key=lambda b:b['row'])
            for col in range(4):
                cells=[row['items'][col] for row in rows]
                assert len({x['draft_key'] for x in cells})==1
                for i in [0,1]:
                    by_origin[i].append(mean(x['utility'] for x,source in zip(cells,origins[k])
                                             if not x['self_edit'] and source==i))
            a0,a1=map(mean,by_origin)
            result=dict(S=s,T=a1,I=a1-s,early=a0,early_net=a0-s,delta=a1-a0,
                        labels=origins[k],columns=by_origin)
        matrices.append(result)
    return dict(block=r,band=z['band'],matrices=matrices,control=digest([z['draft_only'],control]),
                replay=digest(traces),audit=audit,tokens=dict(tokens),truncated=dict(cut),fallback=dict(filled),stats=z)


def load_pin(directory):
    import torch
    f=directory/'state.pt'
    p=json.loads((directory/'READY.json').read_text())
    assert sha(f)==p['sha256']
    state=torch.load(f,map_location='cpu',weights_only=False)
    meta=state['meta']
    assert state['round']==p['round'] and state['questions']==60*p['round'] and not state['pending']
    assert meta['arm']==p['arm'] and p['mode']==meta['sampling'] and p['bench']==meta['config']['env']['name']
    for k,v in meta['versions'].items():
        assert version(k)==v
    from higher import check_sources
    current={path:sha(Path(path)) for path in meta['sources']}
    assert meta['sources']==current
    return state,p



CAP=16
def group_rows(z):
    groups=sorted((b for b in z['sets'] if b['role']=='problem'),key=lambda b:(b['chain'],b['row']))
    assert len(groups)==12
    return [t for b in groups for t in b['items']]

def paired_indices(items,r):
    rng=random.Random(f'paired:{r}')
    a,b=[],[]
    for i in range(0,48,16):
        for j in range(4):
            col=list(range(i+j,i+16,4))
            assert len({items[k]['draft_key'] for k in col})==1
            idx,=[k for k in col if items[k]['self_edit']]
            a.append(idx)
            b.append(rng.choice([k for k in col if k!=idx]))
    return a,b

def probes(e,band,r,excluded):
    import networkx as nx
    kind,lo,hi=band
    rng=random.Random(f'independent-probes-{r}')
    cases=[]
    for _ in range(1000):
        n=rng.randint(lo,hi)
        g=nx.gnp_random_graph(n,rng.uniform(.8,3.8)/n,seed=rng)
        if kind=='diameter':
            comps=[sorted(x) for x in nx.connected_components(g)]
            for u,v in zip(comps,comps[1:]):g.add_edge(rng.choice(u),rng.choice(v))
        obj=dict(n=n,edges=[list(x) for x in g.edges()],query=kind,node=rng.randrange(n))
        task=e.build(None,obj)
        if task.key in excluded:continue
        excluded.add(task.key)
        cases.append(task)
        if len(cases)==24:return cases
    raise ValueError('probe generation')

def teaching(e,pol,comm,select,learner,snapshot,z,rows,r):
    import math, torch
    items=group_rows(z)
    assert len(rows)==384 and all(t.role=='answer' for t in rows)
    ctrl,treat=paired_indices(items,r)
    tasks=probes(e,z['band'],r,{a['key'] for b in z['sets'] for a in b['items']} |
                 {t.key for t in e.holdout('test')})
    model=learner.model
    def restore():
        select(2)
        learner.load_state(snapshot['adapter'],copy.deepcopy(snapshot['optimizer']))
        learner.opt.zero_grad(set_to_none=True)
        torch.manual_seed(17+r)
        model.eval()
    def evaluate():
        req=[nc.Gen(pol.render(e.solver_prompt(t)),1,e.solver_max_tokens,
                    sample_seed=1110000000+24*(r-100000)+i) for i,t in enumerate(tasks)]
        ans=list(seeded_children(lambda g:reference_draw(pol,g),req))
        return [int(e.grade(t,x[0][1]).correct) for t,x in zip(tasks,ans,strict=True)]
    restore()
    before=evaluate()
    results={}
    for name,indices in [('self',ctrl),('inspired',treat)]:
        restore()
        batch=[replace(t,weight=4*t.weight) for k in indices for t in rows[8*k:8*k+8]]
        assert len(batch)==96
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        log=learner.accumulate(batch)
        norm=learner.step(comm)
        assert math.isfinite(norm)
        model.gradient_checkpointing_disable()
        model.eval()
        after=evaluate()
        results[name]=dict(ids=indices,score=after,norm=norm,tokens=log['tokens'],
            Q=mean(items[k]['utility'] for k in indices),gain=mean(after)-mean(before))
    restore()
    return dict(before=before,probe_hash=digest([t.key for t in tasks]),**results,
                G=results['inspired']['gain']-results['self']['gain'],
                D=results['inspired']['Q']-results['self']['Q'])

class FrozenBatch:
    """Only one immutable partner pair and one seed panel. No persistent cache."""
    def __init__(self):
        self.table={}
        self.hit=self.miss=0
    def draw(self,role,gens,generate):
        assert role in ("B","C") and all(g.n==1 and g.sample_seed is not None for g in gens)
        key=(role,tuple(g.sample_seed for g in gens))
        for original,answers in self.table.get(key,()):
            if original==gens:
                self.hit+=1
                return copy.deepcopy(answers)
        self.miss+=1
        answers=list(generate(gens))
        assert len(answers)==len(gens)
        self.table.setdefault(key,[]).append((copy.deepcopy(gens),copy.deepcopy(answers)))
        return answers


def main(mode,pins,out,stage):
    import torch,explore,native_run as nr
    from rsi.core.config import from_dict
    assert __debug__ and mode in ('transfer','feedback','teach')
    assert os.getenv('INA_H_SAMPLING')=='E3'
    assert stage in (100,200,300,400,500)
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')
    anchor,arms={'transfer':(('H0',0),['H0','H1','H0F','H5']),
                 'feedback':(('H0',100),['H0','H1']),
                 'teach':(('H0F',100),['H0F','H5'])}[mode]
    feedbacks=[False,True] if mode=='feedback' else [False]
    def load(a,t):
        data,meta=load_pin(pins/a/f'r{t}')
        assert meta['arm']==a and meta['round']==t and meta['mode']=='E3' and meta['bench']=='erdos'
        return data,meta
    base,p0=load(*anchor)
    cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg=from_dict(base['meta']['config'])
    cfg.policy.model=str((cache/'models'/'Qwen3-4B-Base').resolve())
    data=cache/cfg.env.data_dir
    assert sha(data/'test.jsonl')=='4e4cba90d7d5fbb35bb6f3916a43a31363b134b04043fb09a274043fe0feb4e8'
    e=nr.tasks.create('erdos',str(data));comm=nr.Comm()
    torch.use_deterministic_algorithms(True)
    group=nr.actors(cfg)
    cfg.policy.backend='hf'
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    pol.offline_reference=True
    model=group[0].model
    model.gradient_checkpointing_disable()
    def select(i):
        model.set_adapter(nr.names[i]);model.eval()
        pol.learner=group[i]
    for i,b in enumerate(group):
        b.load_state(base['actors'][i]['adapter'],None)
    memory=base['memory']
    if mode=='feedback':assert len(memory.h_feedback)==9
    out.mkdir(parents=True,exist_ok=True)
    files={}; controls={};drafts={}; norms=[]
    candidates={}
    for a in arms:
        v,p=load(a,stage)
        assert p['zero']==p0['zero']
        candidates[a]=(v['actors'][0]['adapter'],p['sha256'])
        del v
    meta=dict(anchor=p0['sha256'],candidate={a:b[1] for a,b in candidates.items()},mode=mode,
              stage=stage,cap=CAP,script=sha(Path(__file__)),backend='HF-PEFT',solver_draws=8)
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_bytes())==meta
    else:nr.atomic(out/'config.json',meta)
    def run(r,fb,memo=None):
        rows=[]
        with patch.object(explore,'drop',reference_drop):
            result=block(pol,e,comm,select,memory,r,feedback=fb,train=rows,memo=memo)
        z=result['stats']
        assert z['unique']==60 and z['solver_samples']==480 and z['channels']['vd_calls']>0
        assert z['channels'].get('feedback_cells',0)==48*int(fb)
        if fb:result['feedback']=memory.h_feedback['erdos',tuple(z['band'])]
        if mode=='teach':
            result['teaching']=teaching(e,pol,comm,select,group[2],base['actors'][2],z,rows,r)
        return result
    for r in range(100001,100037):
        memo=FrozenBatch() if mode in ('transfer','feedback') else None
        for a in arms:
            group[0].load_state(candidates[a][0],None)
            for fb in feedbacks:
                file=out/f'{r}-{a}-{int(fb)}.json'
                if file.exists():
                    x=json.loads(file.read_bytes())
                else:
                    t=time.monotonic()
                    x=run(r,fb,memo)
                    if r in (100001,100014,100027):
                        y=run(r,fb)
                        assert digest(x)==digest(y),'full paired replay mismatch'
                    x.update(seconds=time.monotonic()-t,arm=a,feedback_on=fb)
                assert x['control']==controls.setdefault((r,fb),x['control'])
                h=digest(x['stats']['draft_only'])
                assert h==drafts.setdefault(r,h)
                if mode=='teach':norms.extend(x['teaching'][k]['norm'] for k in ('inspired','self'))
                if not file.exists():nr.atomic(file,x)
                files[file.name]=sha(file)
                nr.atomic(out/'progress.json',dict(blocks=len(files),target=36*len(arms)*len(feedbacks),updated=time.time(),
                    stage=stage,mode=mode,seconds=x['seconds'],replay=True))
                print('ACT27',file.name,len(files),x['seconds'],flush=True)
        if memo is not None:print('BATCH_REUSE',r,memo.hit,memo.miss,flush=True)
        if mode=='teach' and r==100003:assert any(n>0 for n in norms)
    nr.atomic(out/'complete.json',files)

if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
