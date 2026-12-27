"""Standalone fixed-partner evaluation. Never import this into a training process."""
import copy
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
    """Native V0 logits processor for a diagnostic categorical draw.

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


def position_draw(policy,gens):
    """Greedy selection after deterministic Gumbel perturbation, not greedy answers."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    engine=policy.backend
    assert 0<len(gens)<=24
    prompts=[]
    params=[]
    for g in gens:
        assert g.n==1 and not g.greedy
        prompt=list(policy.encode(g.prompt))
        opts=dict(temperature=0.,seed=g.sample_seed,n=1,max_tokens=g.max_tokens,
                  skip_special_tokens=False,stop_token_ids=list(engine.eos_ids),
                  logits_processors=[PositionNoise(g.sample_seed,g.temperature)])
        if g.prompt.endswith("<answer>\n(1)"):
            opts.update(stop=["</answer>"],include_stop_str_in_output=True)
        else:
            opts.update(detokenize=False)
        if g.choice is not None:
            opts.update(allowed_token_ids=list(policy.allowed(g.choice)),
                        min_tokens=g.choice.length,max_tokens=g.choice.length)
        assert len(prompt)+opts['max_tokens']<=4096
        params.append(SamplingParams(**opts))
        prompts.append(TokensPrompt(prompt_token_ids=prompt))
    engine.check_preemption()
    outputs=engine.llm.generate(prompts,params,lora_request=engine.lora,use_tqdm=False)
    engine.check_preemption()
    for g,res in zip(gens,outputs,strict=True):
        item,=res.outputs
        ids=list(item.token_ids)
        assert ids and (g.choice is None or (len(ids)==g.choice.length and
                     all(t in policy.allowed(g.choice) for t in ids)))
        yield [(ids,policy.decode(ids),item.finish_reason=='length')]


def seeded_children(generate, batch):
    """Keep each logical draw in its own native vLLM RNG stream.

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
    if getattr(policy.backend,"native",False):
        generate=lambda gens: position_draw(policy,gens)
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
            # No change to vLLM's per-prompt seeds, n, ordering or U24 budget.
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
    group=nr.actors(cfg)
    for i,b in enumerate(group):
        z=base['actors'][i]['adapter']
        assert z.keys()==b.params.keys()
        b.load_state(z,None)
    cfg.policy.enforce_eager=True
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    pol.backend.eos_ids=[151645,151643]
    router=nr.Router(group,pol,comm)
    router.publish(p0['round'])
    panel={}
    for r in range(100001,100017):
        def capture_panel():
            audit=[]
            proposals=block(pol,e,comm,router.select,base['memory'],r,capture=True,
                            trace_sink=audit)
            return proposals,audit
        panel[r],trace=capture_panel()
        if r==100001:
            # Check generated tokens before spending the rest of the panel.
            _,again=capture_panel()
            assert trace and again
            verify_replay(dict(audit=trace),dict(audit=again))
            print('EARLY_PANEL_VERIFIED',len(trace),flush=True)
        print('PANEL_READY',r,flush=True)
    pol.backend.check_preemption()
    new_a=other['actors'][0]['adapter']
    assert new_a.keys()==group[0].params.keys()
    group[0].load_state(new_a,None)
    router.publish(p0['round']+1)
    output.mkdir(parents=True,exist_ok=True)
    meta=dict(sampling='native-position-gumbel-v1',eager=True,prefix=p0['sha256'],arm=p1['arm'],stage=p1['round'],candidate=p1['sha256'],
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
            result=block(pol,e,comm,router.select,base['memory'],r,early=panel[r])
            pol.backend.check_preemption()
            if r==100001:
                replay=block(pol,e,comm,router.select,base['memory'],r,early=panel[r])
                verify_replay(result,replay)
                print('PAIRED_REPLAY_VERIFIED',r,len(result['audit']),flush=True)
                pol.backend.check_preemption()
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
