"""Frozen B, C and memory. Use the original F2 (CRUX) checkout."""
import os,sys,json,time,hashlib,signal
from pathlib import Path
from unittest.mock import patch
from collections import Counter
from statistics import fmean
from diagnostics.paired import load_pin,digest,nc,sha
from rsi.core.config import from_dict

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
                    if 'measured_at' in t:
                        assert stage==2 and t['measured_at']<r
                        continue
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


def summarize(blocks):
    out={}
    for control in (False,True):
        rows=[(z['band'],t) for z in blocks for g in z['sets'] if g['role']=='problem'
              for t in g['items'] if t['self_edit']==control]
        motifs=Counter()
        for band,t in rows:
            obj=t['obj']
            if isinstance(obj,dict) and 'ops' in obj:
                key=(band,tuple(str(x[0] if isinstance(x,list) else x).split('(')[0] for x in obj['ops']))
                if t['complete_mixed']:motifs[str(key)]+=1
        out['self' if control else 'inspired']=dict(n=len(rows),q=fmean(t['utility'] for b,t in rows),
            mixed=sum(t['complete_mixed'] for b,t in rows),hits=[sum(t['hits']==h for b,t in rows) for h in range(9)],
            structures=dict(motifs),distinct=len({str(t['key']) for b,t in rows}),copies=sum(t['copy'] for b,t in rows),changed=sum(t['key']!=t['draft_key'] for b,t in rows))
    out['delta']=out['inspired']['q']-out['self']['q']
    return out

def main(root,candidate,output):
    import native_run as nr
    import torch
    signal.signal(signal.SIGTERM,signal.SIG_DFL)
    assert __debug__ and os.environ['INA_NATIVE']=='1' and os.environ['VLLM_USE_V1']=='0'
    assert torch.cuda.device_count()==1 and os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')==str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    assert output not in (root,candidate)
    base,p0=load_pin(root/'pins/r100')
    name=p0['bench']
    size=base['meta']['size']
    assert name=='crux' and p0['arm'] in ('F2','F2ND') and size==4
    assert p0['mode']=='E3' and p0['round']==100
    cfg=from_dict(base['meta']['config'])
    cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg.policy.model=str((cache/'models'/f'Qwen3-{size}B-Base').resolve())
    assert cfg.policy.prefix_caching is False
    data=str(cache/cfg.env.data_dir)
    e=nr.BaseKnights(data_dir=data) if name=='knights' else nr.tasks.create(name,data)
    comm=nr.Comm()
    group=nr.actors(cfg)
    for i,b in enumerate(group):
        b.load_state(base['actors'][i]['adapter'],None)
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    pol.backend.omega_stream=False
    pol.backend.eos_ids=[151645,151643]
    cap=pol.backend.capacity
    assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
    router=nr.Router(group,pol,comm)
    history={}
    controls={}
    original=nc.cycle
    def paired(*args):
        assert args[-1]=='H1'
        return original(*args[:-1],'F2')
    output.mkdir(parents=True,exist_ok=True)
    n=20 if name=='knights' else 16
    script=sha(Path(__file__))
    with patch.object(nc,'cycle',paired):
        for stage in range(0,401,100):
            state,p=load_pin(candidate/'pins'/f'r{stage}')
            assert all(p[k]==p0[k] for k in ('bench','mode')) and p['round']==stage
            assert p['arm'] in ('F2','F2ND')
            if stage==0:arm=p['arm']
            assert arm==p['arm']
            def protocol(m):
                assert m['delayed']==(m['arm']=='F2')
                return {k:(dict(v,name='crux') if k=='config' else v)
                        for k,v in m.items() if k not in ('arm','delayed')}
            assert protocol(state['meta'])==protocol(base['meta']), 'training protocol mismatch'
            group[0].load_state(state['actors'][0]['adapter'],None)
            del state
            router.publish(stage+1)
            folder=output/f'r{stage}'
            meta=dict(candidate=arm,partner=p0['arm'],prefix=p0['sha256'],stage=stage,sha=p['sha256'],script=script,bench=name)
            if (folder/'meta.json').exists():assert json.loads((folder/'meta.json').read_text())==meta
            else:nr.atomic(folder/'meta.json',meta)
            batch=[]
            for i in range(n):
                r=100001+i
                dest=folder/f'{r}.json'
                def evaluate():
                    z=block(pol,e,comm,router.select,base['memory'],r)
                    assert pol.backend.check_preemption()==0
                    return z
                if dest.exists():z=json.loads(dest.read_text())
                else:
                    z=evaluate()
                    if i==0:assert digest(evaluate())==digest(z),'replay mismatch'
                assert z['block']==r and z['control']==controls.setdefault(i,z['control']),'control drift'
                if not dest.exists():nr.atomic(dest,z)
                batch.append(z['stats'])
                nr.atomic(output/'progress.json',dict(done=(stage//100)*n+i+1,total=n*5,stage=stage,
                          eval_pre=0,time=int(time.time())))
                print('DIAG',stage,i+1,n,flush=True)
            history[str(stage)]=summarize(batch)
            nr.atomic(folder/'summary.json',history[str(stage)])
    pol.close()
    nr.atomic(output/'complete.json',history)
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
