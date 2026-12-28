"""Paired CRUX evaluation with one realized control per partner and seed.
A frozen R0 trajectory is shared only when its initial adapter identity agrees.
No training state is written. All samples remain in the local experiment store.
"""
import copy, fcntl, hashlib, json, os, signal, sys, time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean,mean
from unittest.mock import patch
import explore
import native_cycle as nc
import scale_proposals as prop
from diagnostics.paired import load_pin
from rsi.core.config import from_dict
from rsi.train.local_ckpt import sha

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class Tape:
    """Capture seeded batches in order. Separate control and treatment streams."""
    def __init__(self, shared=None, full=None):
        self.data={'control':[], 'treatment':[]}
        self.source={} if shared is None else {'control':shared}
        if full is not None:self.source=full
        self.index=Counter()
        self.fixed=False
        self.mask=None

    @property
    def lane(self):
        return 'control' if self.fixed else 'treatment'

    def draws(self, original, policy, gens, mode, seed, numeric, channels):
        # Masked batches must run through the real E3 hook when sampled. A
        # recorded batch incurs no forward pass and restores its measured counters.
        self.mask=[mode,seed,numeric]
        before=channels.copy()
        try:
            if self.lane in self.source:
                out=policy.generate(gens)
                channels.update(self.data[self.lane][-1]['counts'])
                return out
            out=original(policy,gens,mode,seed,numeric,channels)
            self.data[self.lane][-1]['counts']=dict(channels-before)
            return out
        finally:self.mask=None

    def generate(self, original, req, role, stage):
        lane=self.lane
        key=digest([stage,role,self.mask,[repr(g) for g in req]])
        j=self.index[lane]
        self.index[lane]+=1
        if lane in self.source:
            entry=self.source[lane][j]
            assert entry['key']==key, ('input drift',lane,j,stage,role)
            ans=copy.deepcopy(entry['answers'])
            assert digest(ans)==entry['sha'], 'response drift'
        else:
            ans=list(original(req))
            entry=dict(key=key,answers=copy.deepcopy(ans),sha=digest(ans))
        assert len(ans)==len(req) and all(len(x)==g.n for g,x in zip(req,ans))
        self.data[lane].append(entry)
        return ans

    def verify(self):
        for lane,items in self.source.items():
            assert self.index[lane]==len(items), ('unconsumed batches',lane)

def block(policy, env, comm, select, memory, r, tape=None):
    """Three matrices per block. Replay each with the very same frozen prefix memory."""
    if tape is None:tape=Tape()
    original_draws=explore.draws
    generate = policy.generate
    request = prop.request
    edits, control, tokens, cut, filled = [], [], Counter(), Counter(), Counter()
    seed = 10000*r
    assert 100000 <= r < 200000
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
            tape.section={1:'origin',2:'draft'}.get(stage)
            tape.fixed=(stage==2 or (stage>=3 and not group[0]["prior"]))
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
            if role!='proposals':tape.section=None;tape.fixed=(role=='C' and indices==parts[0])
            results=tape.generate(generate,[req[i] for i in indices],role,stage)
            for i,ans in zip(indices,results,strict=True):
                out[i]=ans
                traces.append(digest([req[i].sample_seed,req[i].prompt,[x[0] for x in ans]]))
                tokens[role]+=sum(len(x[0]) for x in ans)
                cut[role]+=sum(x[2] for x in ans)
                if role=='C' and indices==parts[0]:
                    control.append((req[i].prompt,[x[0] for x in ans]))
        return out

    def replay_draws(*args):
        return tape.draws(original_draws,*args)
    with patch.object(nc,'fill',fill),patch.object(policy,'generate',draw),patch.object(explore,'draws',replay_draws):
        _,z=nc.cycle(policy,env,comm,r,select,60,copy.deepcopy(memory),'H1')
    tape.verify()
    assert stage==5 and solves==4 and len(control)==12
    matrices=[]
    for k in range(3):
        a,=[s['items'] for s in z['sets'] if s['chain']==k and s['role']=='inspire']
        t,s=mean(x['treated'] for x in a),mean(x['control'] for x in a)
        result=dict(T=t,S=s,I=t-s)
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

def matched(evaluate,storage,stage,identity,atomic):
    storage.parent.mkdir(parents=True,exist_ok=True)
    with storage.with_suffix('.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        new=not storage.exists()
        if new:
            assert stage==0,'missing R0'
            tape=Tape()
        else:
            data=json.loads(storage.read_text())
            assert data['identity']==identity and digest(data['tape'])==data['sha']
            tape=Tape(full=data['tape']) if not stage else Tape(shared=data['tape']['control'])
        z=evaluate(tape)
        # Re-run the original verifier and reward calculations. Every request
        # must match its recorded prompt, sampling parameters, seed and mask.
        again=evaluate(Tape(full=tape.data))
        assert digest(z)==digest(again), 'scoring drift under identical responses'
        if new:
            atomic(storage,dict(identity=identity,tape=tape.data,sha=digest(tape.data),
                                 control=z['control'],result=digest(z)))
        else:
            assert z['control']==data['control'], 'different realized control'
            if not stage:assert digest(z)==data['result'], 'different initial score'
        z['fixed_tape']=digest(tape.data['control'])
        z['scoring_verified']=True
        z['shared_zero']=not stage
        return z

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
    store=Path(os.environ['INA_REPLAY_ROOT'])
    assert store.is_absolute()
    shared=store/script/p0['sha256']
    with patch.object(nc,'cycle',paired):
        for stage in range(0,401,100):
            state,p=load_pin(candidate/'pins'/f'r{stage}')
            assert all(p[k]==p0[k] for k in ('bench','mode')) and p['round']==stage
            assert p['arm'] in ('F2','F2ND')
            if stage==0:
                arm=p['arm']
                initial=state['digests'][0]
                assert initial and len(initial)==64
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
            order=list(range(n))
            if arm=='F2ND':order=order[n//2:]+order[:n//2]
            for pos,i in enumerate(order):
                r=100001+i
                dest=folder/f'{r}.json'
                def evaluate(tape):
                    z=block(pol,e,comm,router.select,base['memory'],r,tape)
                    assert pol.backend.check_preemption()==0
                    return z
                if dest.exists():z=json.loads(dest.read_text())
                else:
                    key=dict(script=script,partner=p0['sha256'],initial=initial,block=r)
                    z=matched(evaluate,shared/f'{r}.json',stage,key,nr.atomic)
                assert z['scoring_verified'] and z['fixed_tape']
                assert z['block']==r and z['control']==controls.setdefault(i,z['control']),'control drift'
                if not dest.exists():nr.atomic(dest,z)
                batch.append(z['stats'])
                nr.atomic(output/'progress.json',dict(done=(stage//100)*n+pos+1,total=n*5,stage=stage,
                          eval_pre=0,time=int(time.time())))
                print('DIAG',stage,pos+1,n,flush=True)
            history[str(stage)]=summarize(batch)
            nr.atomic(folder/'summary.json',history[str(stage)])
    pol.close()
    nr.atomic(output/'complete.json',history)
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
