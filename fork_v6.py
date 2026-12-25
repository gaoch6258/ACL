"""One-way import of a verified V6 snapshot into a fresh CRUX branch."""
from pathlib import Path
import os, re

def fork_digest(arm):
    if arm not in ('E1','E2','E3'):
        return None
    digest=os.environ['INA_FORK_SHA']
    assert re.fullmatch('[0-9a-f]{64}',digest)
    return digest

def fork_state(meta):
    import torch
    from rsi.train.local_ckpt import sha
    src=Path(os.environ['INA_FORK_PT'])
    assert src.is_absolute() and sha(src)==meta['fork']
    s=torch.load(src,map_location='cpu',weights_only=False)
    m=s['meta']
    assert m['arm']=='V6' and m['special'] and m['world']==1
    assert m['seeds']==meta['seeds'] and m['versions']==meta['versions']
    a,b=m['config'],meta['config']
    assert a['run']['eval_limit']==0 and a['env']['name']=='crux'
    assert a['policy']['model'].endswith('/models/Qwen3-4B-Base')
    assert {k:v for k,v in a.items() if k not in ('name','policy')}=={k:v for k,v in b.items() if k not in ('name','policy')}
    assert dict(a['policy'],model=b['policy']['model'])==b['policy']
    assert not s['pending'] and 0<s['questions']<30000 and 60*s['round']==s['questions']
    assert s['evals'][0]['questions']==0 and s['evals'][-1]['questions']<=s['questions']
    assert all(z['eval_preemptions']==0 and z['eval_max_seqs']==24 and set(z['agents'])=={'C'} for z in s['evals'])
    return s
