"""H series. No parameters or data are exchanged between runs except via a verified pin."""
import hashlib, json, os, shutil
from pathlib import Path
from rsi.train.local_ckpt import atomic, sha

ARMS={f'H{i}':(True,False,True) for i in range(6)}
ARMS['H0F']=ARMS['H0']
ERDOS=('H0','H1','H5','H0F')
NO_DELAY=('H0','H0F','F2ND','F4ND','F4SELF')
FEEDBACK=('H5','H0F','F2','F2ND')
BETA=0.02  # pilot value, per generated token, same objective units as the base KL
WARM=int(os.environ.get('INA_H_FORK_ROUND','100'))
assert 20<=WARM<=100

# Exact H0 source manifest entries from 51ee860, before configurable forks.
PREFIX_SOURCES={
    'higher.py':'2a70f57d2c705003ebc61c148f7ce552af153d477efcbb803d460580a368dbcc',
    'native_run.py':'49b00d006e9ce3e6fcb7fc78ddb97f7a74b22264b9cb4f573c02187c621b8675',
}

def check_sources(old,current):
    if old!=current:
        assert old=={**current,**PREFIX_SOURCES}, 'unexpected H0 source changes'

def boundary(r,formal):
    return (r-(WARM if formal else 0))%20==0

def sampling(bench):
    mode=os.environ.get('INA_H_SAMPLING','E3')
    assert mode=='E3' or (mode=='standard' and bench in ('knights','omega6'))
    return mode

def active(arm,r,trial=False):
    if arm.startswith('F4'):
        from final_four import update_b
        return (True,update_b(r),True)
    if arm=='H2': return (True,False,True)
    if arm=='H3':
        ac=(r!=2) if trial else ((r-WARM-1)//20)%2==0
        return (ac,not ac,True)
    return (True,True,True)

def summary(items,r):
    # Keep the training context short. No held-out examples or gold solutions.
    n=len(items)
    return dict(round=r,n=n,perfect=sum(x['hits']==8 for x in items),
                mixed=sum(0<x['hits']<8 for x in items),zero=sum(x['hits']==0 for x in items),
                cut=sum(x['truncated'] for x in items))

def advice(x):
    return ("Previous student on this family: %d of %d exercises always solved, %d mixed, "
            "%d never solved; %d of %d answers truncated. If mastered, deepen the reasoning; "
            "if out of reach, simplify. Aim for partial success.\n")%(
                x['perfect'],x['n'],x['mixed'],x['zero'],x['cut'],x['n']*8)

def read(path):
    return json.loads(path.read_text())

def warm():
    return Path(os.environ['INA_H_WARM']).resolve()/'formal'/'pins'/f'r{WARM}'

def meta_update(meta,formal,out):
    arm=meta['arm']
    bench=meta['config']['env']['name']
    assert bench in ('crux','knights','omega6','erdos')
    if arm=='H0F':assert bench=='erdos'
    if bench in ('omega6','erdos'):
        assert arm in (ERDOS if bench=='erdos' else ('H0','H1','H5'))
        if bench=='erdos':
            assert sampling(bench)=='E3'
            meta.update(delayed=arm not in NO_DELAY,student_feedback=arm in FEEDBACK,trial_groups=600)
        assert not any(os.environ.get(k) for k in ('INA_H_WARM','INA_H_FORK_ROUND'))
        meta.update(h_start=0,rollout='bounded-u24',trial_required=True)
    meta.update(h_protocol=1,sampling=sampling(bench),stage_beta=BETA if arm=='H4' else 0.)
    if not formal:return
    if bench=='erdos':
        meta.pop('trial_groups')
        meta.update(trial_required=False,acceptance_rounds=[3,10])
        return
    gate=read(out.parent/'trial'/'PASS.json')
    assert gate['arm']==arm and gate['bench']==bench and gate['preemptions']==0
    assert gate['mode']==meta['sampling'] and gate['trial_qph']>=gate['min_qph']
    if bench=='omega6':
        assert gate['zero']==read(out.parent/'trial'/'zero.json')
        return
    if arm!='H0':
        pin=read(warm()/'READY.json')
        assert pin['arm']=='H0' and pin['bench']==bench and pin['round']==WARM and pin['questions']==60*WARM and pin['zero']==read(out.parent/'trial'/'zero.json')
        assert pin['mode']==meta['sampling']
        meta['fork']=pin['sha256']
        meta['fork_round']=WARM

def fork(meta):
    import torch
    src=warm()/'state.pt'
    assert sha(src)==meta['fork']
    state=torch.load(src,map_location='cpu',weights_only=False)
    old=state['meta']
    assert old['arm']=='H0' and old['special'] and old['world']==1
    check_sources(old['sources'],meta['sources'])
    for k in ('versions','seeds','sampling','h_protocol','train_max_seqs','eval_max_seqs'):
        assert old[k]==meta[k],k
    a,b=old['config'],meta['config']
    assert {**a,'name':b['name'],'policy':{**a['policy'],'model':b['policy']['model']}}==b
    assert state['round']==meta['fork_round']==WARM and state['questions']==60*WARM and not state['pending']
    assert state['evals'][0]['questions']==0 and all(not v['eval_preemptions'] for v in state['evals'])
    return state

def pin(out,r,meta,*,snapshot=None):
    src=out/'ckpt'/f'round-{r:06d}.pt'
    dest=out/'pins'/f'r{r}'
    dest.mkdir(parents=True,exist_ok=True)
    if snapshot is not None:
        assert r==WARM and meta['arm']=='H0'
        src,digest=snapshot
    else:
        digest=(src.parent/(src.name+'.sha256')).read_text().strip()
    assert sha(src)==digest
    p=dest/'state.pt'
    def write(f):
        with src.open('rb') as s:shutil.copyfileobj(s,f,4<<20)
    if not p.exists():atomic(p,write)
    assert sha(p)==digest
    from act29 import total
    report=dict(round=r,questions=total(r),sha256=digest,bench=meta['config']['env']['name'],
                arm=meta['arm'],mode=meta['sampling'],zero=read((out if meta.get('acceptance_rounds') else out.parent/'trial')/'zero.json'))
    if r==WARM and report['bench']!='erdos' and not meta['arm'].startswith(('F2','F3','F4')):
        assert meta['arm']=='H0'
        bands={}
        for i in range(r-19,r+1):
            row=read(out/'rounds'/f'round-{i:06d}.json')
            assert row['round']==i and row['questions']==60*i and not row['train_preemptions']
            b=bands.setdefault(str(row['band']),[0,0,0])
            items=[t for z in row['sets'] if z['role']=='problem' for t in z['items']]
            b[0]+=len(items)
            b[1]+=sum(t['complete_mixed'] for t in items)
            b[2]+=row['channels'].get('json_accepted',0)
        report['last20_by_band']=bands
        print('INA_WARM_CHECK',bands,flush=True)
        assert len(bands)==(4 if report['bench']=='crux' else 5)
        assert sum(a[1] for a in bands.values())>0 and sum(a[2] for a in bands.values())>0
    atomic(dest/'READY.json',lambda f:f.write(json.dumps(report,sort_keys=True).encode()))

def state_digest(b):
    import torch
    h=hashlib.sha256()
    for k,p in sorted(b.params.items()):
        h.update(k.encode())
        for v in (p,*b.opt.state.get(p,{}).values()):
            h.update(v.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes() if torch.is_tensor(v) else str(v).encode())
    return h.hexdigest()
