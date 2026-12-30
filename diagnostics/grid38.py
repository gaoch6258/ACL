"""Frozen F4ND CRUX support survey. No optimizer steps or test-set scoring."""
import copy, json, os, sys, time
from pathlib import Path
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

PINS = (40, 200, 400)
STEPS = (4, 16, 32, 64, 96, 128, 160, 192, 224, 256)
TOTAL = len(PINS)*STEPS[-1]

def read(p):
    return json.loads(p.read_bytes())

def rows(z, blocked):
    def q(t):
        h=t['hits']
        assert 0<=h<=8 and h*(8-h)==16*t['utility']
        return h*(8-h)
    assert z['arm']=='F4ND' and z['solver_samples']==480
    for k in range(3):
        sets=[b for b in z['sets'] if b['chain']==k]
        src,=[b['items'] for b in sets if b['role']=='inspire']
        mat=[b['items'] for b in sorted((b for b in sets if b['role']=='problem'), key=lambda b:b['row'])]
        assert len(src)==len(mat)==4
        controls=[]
        for col in zip(*mat):
            assert len({x['draft_key'] for x in col})==1
            c,=[x for x in col if x['self_edit']]
            controls.append(c)
        for i,t in enumerate(src):
            assert t['solver']==1 and all(x['solver']==2 for x in mat[i])
            indices=[j for j,x in enumerate(mat[i]) if not x['self_edit']]
            assert len(indices)==3
            gain=sum(q(mat[i][j])-q(controls[j]) for j in indices)
            assert abs(gain-48*t['future'])<1e-7
            linked=[t]+[x for j in indices for x in (mat[i][j],controls[j])]
            yield dict(chain=k,row=i,key=t['key'],band=z['band'],hits=t['hits'],
                       q16=q(t),gain48=gain,copy=bool(t['copy']),fallback=t['attempt']>=2,
                       overlap=any(x['key'] in blocked for x in linked),cut=sum(x['truncated'] for x in linked))

def support(rs):
    unique={}
    for t in rs:
        if not t['overlap'] and not t['copy']:
            unique.setdefault(t['key'],t)
    hist=Counter((t['band'],t['hits'],t['q16'],t['gain48']) for t in unique.values())
    return dict(raw=len(rs),eligible=len(unique),copies=sum(t['copy'] for t in rs),
                overlap=sum(t['overlap'] for t in rs),fallback=sum(t['fallback'] for t in rs),
                columns=['band','hits','q16','gain48','count'],hist=[[*k,n] for k,n in sorted(hist.items())])

def run(formal,out):
    import native_run as nr,torch
    from rsi.core.config import from_dict
    from diagnostics.paired import load_pin,digest
    from diagnostics.pilot29 import promptkey
    from rsi.train.local_ckpt import sha
    from set_env import build
    assert __debug__ and os.environ['VLLM_USE_V1']=='0' and os.environ['INA_NATIVE']=='1'
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['INA_EXPECTED_UUID'][4:].lower()
    assert not out.is_relative_to(formal) and not formal.is_relative_to(out)
    pins={r:formal/'pins'/f'r{r}' for r in PINS}
    ids={str(r):read(p/'READY.json')['sha256'] for r,p in pins.items()}
    ident=dict(script=sha(Path(__file__)),pins=ids,steps=list(STEPS))
    if (out/'identity.json').exists():assert read(out/'identity.json')==ident
    else:nr.atomic(out/'identity.json',ident)
    samples={r:[] for r in PINS};elapsed=done=0;seals={}
    progress=out/'progress.json'
    def report(state,r,**extra):
        rate=3600*done/elapsed if elapsed else 0
        data=dict(state=state,arm='GRID38',bench='crux',pin=r,done=done,total=TOTAL,
                  seconds=elapsed,rate=rate,eta_h=(TOTAL-done)/rate if rate else None,
                  time=int(time.time()),sources={str(k):len(v) for k,v in samples.items()},
                  eval_pre=0,**extra)
        nr.atomic(progress,data)
        print('GRID38',json.dumps(data),flush=True)
    def record(f,r,i):
        nonlocal done,elapsed
        b=read(f)
        assert b['pin']==ids[str(r)] and b['index']==i and len(b['rows'])==12
        assert b['identity']==digest(ident) and b['stats']['band']=='LSWD'[i%4]
        samples[r].extend(b['rows']);done+=1;elapsed+=b['seconds']
        seals[str(f.relative_to(out))]=sha(f)
    def path(r,i):return out/f'r{r}'/f'b{i:04}.json'
    for r in PINS:
        for i in range(STEPS[-1]):
            if path(r,i).exists():record(path(r,i),r,i)
    report('loading',0)
    states={};comm=nr.Comm()
    for r in PINS:
        base,p=load_pin(pins[r]);meta=base['meta']
        assert (p['arm'],p['round'],p['mode'],p['bench'],meta['size'],meta['delayed'])==('F4ND',r,'E3','crux',4,False)
        assert p['sha256']==ids[str(r)]
        if states:assert config==meta['config']
        config=meta['config']
        states[r]=([a['adapter'] for a in base['actors']],base['memory'])
        del base
    cfg=from_dict(config);cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg.policy.model=str((cache/'models'/'Qwen3-4B-Base').resolve())
    assert cfg.policy.prefix_caching is False
    env=nr.tasks.create('crux',str(cache/cfg.env.data_dir))
    blocked={promptkey(env.solver_prompt(t)[0]['content']) for t in env.holdout('test')}
    assert blocked
    group=nr.actors(cfg)
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    be=pol.backend;be.omega_stream=True;be.stream_tokens=env.solver_max_tokens;be.eos_ids=[151645,151643]
    cap=be.capacity
    assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
    nr.atomic(out/'capacity.json',cap)
    router=nr.Router(group,pol,comm);version=0
    for end in STEPS:
        for r in PINS:
            remaining=[i for i in range(end) if not path(r,i).exists()]
            if not remaining:continue
            weights,memory=states[r]
            for g,a in zip(group,weights,strict=True):
                assert a.keys()==g.params.keys()
                g.load_state(a,None)
            version+=1;router.publish(version);report('running',r)
            for i in remaining:
                if nr.stopping:report('paused',r);return
                begin=time.monotonic()
                # Independent block seeds survive interleaving, reloads and restarts.
                rid=300001+1000*PINS.index(r)+i
                original=pol.generate
                calls=0
                def draw(req):
                    nonlocal calls
                    calls+=1
                    assert len(req)<1000 and calls<100
                    return original([replace(x,sample_seed=380000000+(rid-300000)*100000+calls*1000+j) for j,x in enumerate(req)])
                be.stream_stats=[]
                with patch.object(pol,'generate',draw):
                    _,z=nr.cycle(pol,env,comm,rid,router.select,60,copy.deepcopy(memory),'F4ND')
                assert be.check_preemption()==0
                assert [s['groups'] for s in be.stream_stats]==[12,48] and z['channels']['vd_calls']>0
                overlap=set()
                for s in z['sets']:
                    for x in s['items']:
                        task=build(env,x['obj'],'code_o')
                        assert task['key']==x['key']
                        if promptkey(task['prompt'][0]['content']) in blocked:overlap.add(x['key'])
                rr=list(rows(z,overlap))
                f=path(r,i)
                nr.atomic(f,dict(identity=digest(ident),pin=ids[str(r)],index=i,rid=rid,
                         rows=rr,stats=z,stream=be.stream_stats,seconds=time.monotonic()-begin))
                record(f,r,i)
                hist=support(samples[r]);nr.atomic(f.parent/'support.json',hist)
                report('running',r,eligible=hist['eligible'],peak=[s['peak'] for s in be.stream_stats],band=z['band'])
        nr.atomic(out/f'wave{end}.json',{str(r):support(samples[r][:end*12]) for r in PINS})
    assert done==TOTAL
    nr.atomic(out/'manifest.json',seals)
    report('done',0)
    nr.atomic(out/'complete.json',read(progress))

if __name__=='__main__':
    dest=Path(sys.argv[2]).resolve()
    try:run(Path(sys.argv[1]).resolve(),dest)
    except BaseException as e:
        import native_run as nr
        p=dest/'progress.json'
        if p.exists() and not (dest/'complete.json').exists():
            d=read(p);d.update(state='failed',error=type(e).__name__,time=int(time.time()),eval_pre=int('preemption' in str(e).lower()))
            nr.atomic(p,d)
        raise
