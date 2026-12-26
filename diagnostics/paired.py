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


class Captured(Exception):
    pass


def block(policy, env, comm, select, memory, r, early=None, capture=False):
    """Three matrices per block. Replay each with the very same frozen prefix memory."""
    generate = policy.generate
    request = prop.request
    edits, control, tokens, cut, filled = [], [], Counter(), Counter(), Counter()
    seed = 10000*r
    assert 100000 <= r < 200000
    origins=[]
    traces=[]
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
            for i,ans in zip(indices,generate([req[i] for i in indices]),strict=True):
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
                replay=digest(traces),tokens=dict(tokens),truncated=dict(cut),fallback=dict(filled),stats=z)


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
    graph=p0['bench']=='erdos'
    assert p0['arm']=='H0' and (p0['round']==0 if graph else 20<=p0['round']<=100)
    other,p1=(base,p0) if candidate==prefix else load_pin(candidate)
    assert all(p1[k]==p0[k] for k in ['bench','mode','zero'])
    if graph:
        assert p0['mode']=='E3' and p1['arm'] in ('H0','H0F','H1','H5')
        assert other is base or p1['round'] in range(100,501,100)
        a,b=base['meta'],other['meta']
        assert a['h_start']==b['h_start']==0
        assert all(a[k]==b[k] for k in ('sources','versions','seeds','erdos_sha256','kv_blocks','head_chunk'))
        assert a['config']['policy']==b['config']['policy']
        def signature(pin):
            return json.loads((pin.parents[1]/'zero.json').read_text())
        assert signature(prefix)==signature(candidate)
        os.environ['INA_ERDOS_40G']='1'
    elif other is not base:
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
    if graph:
        assert sha(Path(data)/'test.jsonl')==base['meta']['erdos_sha256']
    blocks=range(100001,100001+(36 if graph else 16))
    e=nr.BaseKnights(data_dir=data) if name=='knights' else nr.tasks.create(name,data)
    comm=nr.Comm()
    group=nr.actors(cfg)
    for i,b in enumerate(group):
        z=base['actors'][i]['adapter']
        assert z.keys()==b.params.keys()
        b.load_state(z,None)
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    if graph:
        assert pol.backend.capacity['blocks']==base['meta']['kv_blocks']
        pol.backend.omega_stream=False  # separate independent self-edit controls
    pol.backend.eos_ids=[151645,151643]
    router=nr.Router(group,pol,comm)
    router.publish(p0['round'])
    panel={r:block(pol,e,comm,router.select,base['memory'],r,capture=True) for r in blocks}
    pol.backend.check_preemption()
    new_a=other['actors'][0]['adapter']
    assert new_a.keys()==group[0].params.keys()
    group[0].load_state(new_a,None)
    router.publish(p0['round']+1)
    output.mkdir(parents=True,exist_ok=True)
    meta=dict(prefix=p0['sha256'],arm=p1['arm'],stage=p1['round'],candidate=p1['sha256'],
              bench=name,mode=p0['mode'],script=sha(Path(__file__)),device=torch.cuda.get_device_name(0))
    if (output/'meta.json').exists():
        assert json.loads((output/'meta.json').read_text())==meta
    else:
        nr.atomic(output/'meta.json',meta)
    files={}
    for r in blocks:
        dest=output/f'{r}.json'
        start=time.monotonic()
        if not dest.exists() or r==100001:
            result=block(pol,e,comm,router.select,base['memory'],r,early=panel[r])
            pol.backend.check_preemption()
            if r==100001:
                replay=block(pol,e,comm,router.select,base['memory'],r,early=panel[r])
                assert digest(result)==digest(replay),'non-reproducible diagnostic'
                pol.backend.check_preemption()
            if dest.exists():
                old=json.loads(dest.read_text())
                old.pop('seconds_including_replay')
                assert digest(result)==digest(old)
            else:
                nr.atomic(dest,dict(result,seconds_including_replay=time.monotonic()-start))
        files[dest.name]=sha(dest)
        print('PAIRED',r,flush=True)
    nr.atomic(output/'complete.json',files)
    pol.close()


if __name__=='__main__':
    main(*(Path(x).resolve() for x in sys.argv[1:]))
