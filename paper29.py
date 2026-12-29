"""CRUX F4 group-size and paired R76 interventions. One arm per process."""
from pathlib import Path
import os, json, math
from rsi.train.local_ckpt import sha
ARM=os.getenv('PAPER_ARM','')
FORK=ARM in ('R76ND','R76FB','R76FBND')
START=76 if FORK else 0
G={'G4':4,'G16':16}.get(ARM,8)
FROZEN=ARM in ('R76FB','R76FBND')
DELAY=ARM not in ('R76ND','R76FBND')

def describe(meta):
    assert ARM in ('R76ND','R76FB','R76FBND','G4','G16')
    assert meta['config']['env']['name']=='crux' and meta['arm']=='F4' and meta['size']==4
    meta.update(paper_arm=ARM,group_size=G,delayed=DELAY,freeze_after=76 if FROZEN else None,
                start_round=START,acceptance_rounds=[START+i for i in (1,3,10)])
    if FROZEN:meta['f4']['total_b']=40
    if FORK:
        pin=Path(os.environ['PAPER_PIN'])
        info=json.loads((pin/'READY.json').read_text())
        assert (info['round'],info['questions'],info['arm'],info['bench'],info['mode'])==(76,4560,'F4','crux','E3')
        assert pin.is_absolute() and len(info['sha256'])==64 and info['zero']
        meta.update(fork=info['sha256'],source_zero=info['zero'])

def restore(meta):
    import torch
    file=Path(os.environ['PAPER_PIN'])/'state.pt'
    assert sha(file)==meta['fork']
    state=torch.load(file,map_location='cpu',weights_only=False)
    assert (state['round'],state['questions'],state['version'])==(76,4560,76) and not state['pending']
    assert len(state['actors'])==3 and len(state['rng'])==1 and state['evals'][0]['questions']==0
    src=state['meta']
    for k in ('seeds','arm','size','world','versions','train_max_seqs','eval_max_seqs','sampling','special'):
        assert src[k]==meta[k],k
    assert src['delayed'] and src['f4']['total_b']==84
    import copy
    cfg=copy.deepcopy(src['config'])
    assert Path(cfg['policy']['model']).name==Path(meta['config']['policy']['model']).name
    cfg['policy']['model']=meta['config']['policy']['model']
    assert cfg==meta['config'], 'source configuration mismatch'
    return state

def accept(out,meta,step):
    from native_check import verify
    digest=verify(out,step)
    rows=[json.loads((out/'rounds'/f'round-{r:06d}.json').read_text()) for r in range(START+1,step+1)]
    ev=[json.loads(v) for v in (out/'evals.jsonl').read_text().splitlines()]
    assert ev and all(x['agents']['C']['total']==800 and x['eval_max_seqs']==24 and not x['eval_preemptions'] for x in ev)
    for i,row in enumerate(rows,START+1):
        assert row['questions']==60*i and row['round']==i and row['solver_samples']==60*G
        assert not row['train_preemptions'] and row['unique']==60
        assert [s['groups'] for s in row['stream']]==[12,48]
        assert all(s['tokens']>0 and min(24, (24//G)*G)<=s['peak']<=24 for s in row['stream'])
        assert row['h_active']==[True,not FROZEN and (i<=40 or (i-1)%40>=36),True]
        updates=row['ranks'][0]['updates']
        assert all(math.isfinite(z['norm']) for z in updates)
        assert bool(updates[1].get('frozen'))== (not row['h_active'][1])
        if not DELAY:
            assert all(t['adv']==(-.5 if t['copy'] else 0.) for g in row['sets'] if g['role']=='inspire' for t in g['items'])
        assert row['f4']['treated']['n']==36 and row['f4']['control']['n']==12
        assert row['channels']['vd_samples']>0
    speed=len(rows)/sum(1/r['qph'] for r in rows)
    if len(rows)>=3:
        assert any(z['ranks'][0]['updates'][2]['norm']>0 for z in rows)
        assert speed>=100 or sum(x['tokens'] for r in rows for x in r['stream'])/sum(x['sec'] for r in rows for x in r['stream'])>=300
    return dict(arm='F4',paper_arm=ARM,groups=step*60,trial_qph=speed,sha256=digest,sources=meta['sources'])
