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
    for start in range(0,len(flat),24):
        part=flat[start:start+24]
        for req,items in zip(part,generate(part),strict=True):
            assert len(items)==1
            out.append(items[0])
    offset=0
    for g in batch:
        yield out[offset:offset+g.n]
        offset+=g.n


class Captured(Exception):
    pass


def block(policy, env, comm, select, memory, r, early=None, capture=False, trace_sink=None):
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
            for i,ans in zip(indices,seeded_children(generate,batch),strict=True):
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
            _,z=nc.cycle(policy,env,comm,r,select,60,copy.deepcopy(memory),'H1')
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
    if meta['arm']=='H0':
        check_sources(meta['sources'],current)
    else:
        assert meta['sources']==current
    return state,p


def main(prefix,candidate,output):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import native_run as nr
    from rsi.core.config import from_dict
    import torch
    assert __debug__ and os.environ['INA_NATIVE']=='1' and os.environ['VLLM_USE_V1']=='0'
    assert torch.cuda.device_count()==1 and os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')==str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    base,p0=load_pin(prefix)
    assert p0['arm']=='H0' and 20<=p0['round']<=100
    other,p1=(base,p0) if candidate==prefix else load_pin(candidate)
    assert all(p1[k]==p0[k] for k in ['bench','mode','zero'])
    if other is not base:
        assert p1['round'] in [300,500]
        if p1['arm']!='H0':
            assert other['meta']['fork']==p0['sha256']
        else:
            assert prefix.parent==candidate.parent
    os.environ['INA_H_SAMPLING']=p0['mode']
    name=p0['bench']
    cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg=from_dict(base['meta']['config'])
    cfg.policy.model=str((cache/'models'/'Qwen3-4B-Base').resolve())
    data=str(cache/cfg.env.data_dir)
    e=nr.BaseKnights(data_dir=data) if name=='knights' else nr.tasks.create(name,data)
    comm=nr.Comm()
    torch.use_deterministic_algorithms(True)
    group=nr.actors(cfg)
    for i,b in enumerate(group):
        z=base['actors'][i]['adapter']
        assert z.keys()==b.params.keys()
        b.load_state(z,None)
    assert name=='knights' and p0['mode']=='E3'
    cfg.policy.backend='hf'
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    pol.offline_reference=True
    model=group[0].model
    print('REFERENCE_BACKEND transformers SDPA, 24 sequences maximum, no paged KV',flush=True)
    model.gradient_checkpointing_disable()
    model.eval()
    def select(i):
        model.set_adapter(nr.names[i])
        model.eval()
        assert model.active_adapter==nr.names[i]
        pol.learner=group[i]
    old_a=base['actors'][0]['adapter']
    new_a=other['actors'][0]['adapter']
    assert new_a.keys()==old_a.keys()==group[0].params.keys()
    def capture_panel(r):
        select(0)
        group[0].load_state(old_a,None)
        trace=[]
        proposals=block(pol,e,comm,select,base['memory'],r,capture=True,trace_sink=trace)
        return proposals,trace
    def full_block(r):
        early,trace=capture_panel(r)
        if r==100001:
            _,again=capture_panel(r)
            assert trace and again
            verify_replay(dict(audit=trace),dict(audit=again))
            print('EARLY_PANEL_VERIFIED',len(trace),flush=True)
        print('PANEL_READY',r,flush=True)
        group[0].load_state(new_a,None)
        import explore
        with patch.object(explore,'drop',reference_drop):
            result=block(pol,e,comm,select,base['memory'],r,early=early)
        assert result['stats']['channels']['vd_calls']>0
        result['early_trace']=digest(trace)
        return result
    output.mkdir(parents=True,exist_ok=True)
    meta=dict(sampling='hf-reference-position-v1',batch_cap=24,prefix=p0['sha256'],arm=p1['arm'],stage=p1['round'],candidate=p1['sha256'],
              bench=name,mode=p0['mode'],script=sha(Path(__file__)),device=torch.cuda.get_device_name(0))
    if (output/'meta.json').exists():
        assert json.loads((output/'meta.json').read_text())==meta
    else:
        nr.atomic(output/'meta.json',meta)
    files={}
    for r in range(100001,100017):
        dest=output/f'{r}.json'
        start=time.monotonic()
        if not dest.exists() or r==100001:
            result=full_block(r)
            if r==100001:
                replay=full_block(r)
                verify_replay(result,replay)
                print('PAIRED_REPLAY_VERIFIED',r,len(result['audit']),flush=True)
            if dest.exists():
                old=json.loads(dest.read_text())
                old.pop('seconds_including_replay')
                verify_replay(result,old)
            else:
                nr.atomic(dest,dict(result,seconds_including_replay=time.monotonic()-start))
        files[dest.name]=sha(dest)
        print('PAIRED',r,flush=True)
    nr.atomic(output/'complete.json',files)
    pol.close()


if __name__=='__main__':
    main(*(Path(x).resolve() for x in sys.argv[1:]))
