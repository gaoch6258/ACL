"""Admit only predeclared 4B experiments. Never rebuild a missing parent from scratch."""
import hashlib,json,os
from pathlib import Path
from rsi.train.local_ckpt import sha

PARENTS={'H1C':('H0',40),'H2ND':('H0',40),'F2FB':('F2',100),'F2NDFB':('F2ND',100)}
def manifest(s):
    return hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':')).encode()).hexdigest()
H_SOURCE = ['3b277e3dc5e20c96a3c890b32f74506050d13d06383660341449db00a1770402', 'fdf2f9a4ebd96808d1fb523ebc63c747af62cacd263e9467cd663242b4171092']
F_SOURCE = '36304180f2da1a0913ea8c7a8d6aa6449dcb25afa65f0b738938610e963cb3af'

def configure(meta,out):
    arm=meta['arm']
    source,r=PARENTS[arm]
    bench=meta['config']['env']['name']
    assert (arm,bench) in {('H1C','crux'),('H2ND','crux'),('F2FB','crux'),('F2NDFB','crux'),('F2FB','knights')}
    pin=Path(os.environ['INA_PARENT_PIN']).resolve(strict=True)
    p=json.loads((pin/'READY.json').read_bytes())
    assert p['arm']==source and p['round']==r and p['questions']==60*r
    assert p['bench']==bench and p['mode']==meta['sampling']=='E3' and p['zero']
    assert p['sha256']==os.environ['INA_PARENT_SHA']==sha(pin/'state.pt')
    meta.update(fork=p['sha256'],fork_round=r,fork_arm=source,freeze_after=r,
                delayed=arm in ('F2FB','H1C'),acceptance_rounds=[r+3,r+10],trial_required=False)
    return p['zero']

def load(meta):
    import torch
    pin=Path(os.environ['INA_PARENT_PIN'])/'state.pt'
    assert sha(pin)==meta['fork']
    state=torch.load(pin,map_location='cpu',weights_only=False)
    old=state['meta']
    assert old['arm']==meta['fork_arm'] and old['special'] and old['world']==1
    assert manifest(old['sources']) in (H_SOURCE if old['arm']=='H0' else [F_SOURCE])
    for k in ('versions','seeds','sampling','train_max_seqs','eval_max_seqs'):
        assert old[k]==meta[k],k
    if old['arm']=='H0':assert old['h_protocol']==1
    else:
        for k in ('size','structural','student_feedback','delayed','local_columns','rollout'):
            assert old[k]==meta[k],k
        assert state['memory'].f2_cases
    a,b=old['config'],meta['config']
    assert {**a,'name':b['name'],'policy':{**a['policy'],'model':b['policy']['model']}}==b
    assert state['round']==state['version']==meta['fork_round'] and state['questions']==60*state['round'] and not state['pending']
    assert state['evals'][0]['questions']==0 and all(not v['eval_preemptions'] and v['eval_max_seqs']==24 for v in state['evals'])
    return state

def check(out,meta,step):
    from native_check import verify
    import math
    from field_budget import BANDS
    def read(p):return json.loads((out/p).read_bytes())
    bench=meta['config']['env']['name']
    base=meta['freeze_after']
    assert step-base in (3,10)
    cap=read('capacity.json')
    assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
    rows=[read(f'rounds/round-{i:06d}.json') for i in range(base+1,step+1)]
    coverage=meta['arm']=='H1C'
    digests=set()
    downweighted=0
    signals=0
    for i,v in enumerate(rows,base+1):
        assert v['round']==i and v['arm']==meta['arm'] and v['questions']==i*60 and v['solver_samples']==480
        assert not v['train_preemptions'] and v['h_active']==[True,coverage,True]
        u=v['ranks'][0]['updates']
        assert all(math.isfinite(x['norm']) for x in u)
        if coverage:
            assert not v['h_frozen'] and not u[1].get('frozen')
            items=[t for g in v['sets'] if g['role']=='problem' for t in g['items']]
            assert len(items)==48
            for t in items:
                assert t['utility']==t['raw_q']
                assert math.isclose(t['coverage_q'],t['raw_q']/math.sqrt(1+t['coverage_prior']))
                downweighted+=int(t['coverage_q']<t['raw_q'])
        else:
            digests.add(v['h_frozen']['1'])
            assert u[1]['frozen'] and not u[1]['norm']
        c=v['channels']
        assert c['vd_calls']>0 and c['vd_samples']>0
        if meta['arm'].startswith('F2'):
            assert c['feedback_cells']==48 and c['feedback_source_round']==i-len(BANDS[bench])
            assert [x['groups'] for x in v['stream']]==[12,48]
            assert 0<=c.get('local_feedback_cells',0)<=24
        a=[t for g in v['sets'] if g['role']=='inspire' for t in g['items']]
        assert len(a)==12 and len(v['future'])==12
        for t in a:
            assert abs(t['future']-t['treated']+t['control'])<1e-8
            if not meta['delayed']:assert t['adv']==(-.5 if t['copy'] else 0.)
            signals+=int(not t['copy'] and t['adv']!=0)
    assert len(digests)==int(not coverage) and all(any(v['ranks'][0]['updates'][j]['norm']>0 for v in rows) for j in ((0,1,2) if coverage else (0,2)))
    if step-base==10:
        assert signals or not meta['delayed']
        assert sum(v['channels']['h_complete_mixed'] for v in rows)>0
    ev=[json.loads(x) for x in (out/'evals.jsonl').read_text().splitlines()]
    assert ev and all(e['eval_max_seqs']==24 and not e['eval_preemptions'] for e in ev)
    speed=3600*60*len(rows)/sum(v['ranks'][0]['sec'] for v in rows)
    floor={'crux':360,'knights':480,'erdos':360,'omega6':240}[bench]
    assert speed>=floor,(speed,floor)
    return dict(arm=meta['arm'],bench=bench,groups=step*60,trial_qph=speed,min_qph=floor,
                preemptions=0,sources=meta['sources'],frozen_b=None if coverage else digests.pop(),downweighted=downweighted,sha256=verify(out,step),
                delayed_samples=signals,mode=meta['sampling'])
