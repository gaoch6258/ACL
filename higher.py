"""H series. No parameters or data are exchanged between runs except via a verified pin."""
import hashlib, json, os, shutil
from pathlib import Path
from rsi.train.local_ckpt import atomic, sha

ARMS={f'H{i}':(True,False,True) for i in range(6)}
BETA=0.02  # pilot value, per generated token, same objective units as the base KL
WARM=100

def sampling(bench):
    mode=os.environ.get('INA_H_SAMPLING','E3')
    assert mode=='E3' or (mode=='standard' and bench=='knights')
    return mode

def active(arm,r,trial=False):
    if arm=='H2': return (True,False,True)
    if arm=='H3':
        ac=(r!=2) if trial else ((r-101)//20)%2==0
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
    return Path(os.environ['INA_H_WARM']).resolve()/'formal'/'pins'/'r100'

def meta_update(meta,formal,out):
    arm=meta['arm']
    bench=meta['config']['env']['name']
    assert bench in ('crux','knights')
    meta.update(h_protocol=1,sampling=sampling(bench),stage_beta=BETA if arm=='H4' else 0.)
    if not formal:return
    gate=read(out.parent/'trial'/'PASS.json')
    assert gate['arm']==arm and gate['bench']==bench and gate['preemptions']==0
    assert gate['mode']==meta['sampling'] and gate['trial_qph']>=gate['min_qph']
    if arm!='H0':
        pin=read(warm()/'READY.json')
        assert pin['bench']==bench and pin['round']==100 and pin['zero']==read(out.parent/'trial'/'zero.json')
        assert pin['mode']==meta['sampling']
        meta['fork']=pin['sha256']

def fork(meta):
    import torch
    src=warm()/'state.pt'
    assert sha(src)==meta['fork']
    state=torch.load(src,map_location='cpu',weights_only=False)
    old=state['meta']
    assert old['arm']=='H0' and old['special'] and old['world']==1
    for k in ('versions','seeds','sampling','sources','h_protocol','train_max_seqs','eval_max_seqs'):
        assert old[k]==meta[k],k
    a,b=old['config'],meta['config']
    assert {**a,'name':b['name'],'policy':{**a['policy'],'model':b['policy']['model']}}==b
    assert state['round']==100 and state['questions']==6000 and not state['pending']
    assert state['evals'][0]['questions']==0 and all(not v['eval_preemptions'] for v in state['evals'])
    return state

def pin(out,r,meta):
    src=out/'ckpt'/f'round-{r:06d}.pt'
    dest=out/'pins'/f'r{r}'
    dest.mkdir(parents=True,exist_ok=True)
    digest=(src.parent/(src.name+'.sha256')).read_text()
    assert sha(src)==digest
    p=dest/'state.pt'
    def write(f):
        with src.open('rb') as s:shutil.copyfileobj(s,f,4<<20)
    if not p.exists():atomic(p,write)
    assert sha(p)==digest
    report=dict(round=r,questions=r*60,sha256=digest,bench=meta['config']['env']['name'],
                arm=meta['arm'],mode=meta['sampling'],zero=read(out.parent/'trial'/'zero.json'))
    if r==100:
        assert meta['arm']=='H0'
        bands={}
        for i in range(81,101):
            row=read(out/'rounds'/f'round-{i:06d}.json')
            assert not row['train_preemptions']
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
            h.update(v.detach().cpu().numpy().tobytes() if torch.is_tensor(v) else str(v).encode())
    return h.hexdigest()
