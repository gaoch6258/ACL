"""Pre-registered INA experiments. Only B proposal sampling changes in E2/E3."""
from contextlib import contextmanager
from math import sqrt
import hashlib
import json
import os

ARMS = {f"E{i}": (True, i in (4, 5), i != 6) for i in range(1,7)}

def sampling(arm):
    if arm == 'E5':
        choice = os.environ['INA_E5_WINNER']
        if choice not in ('E2','E3'):
            raise ValueError("E5 requires results of both matched tests")
        return choice
    return arm if arm in ('E2','E3') else 'standard'

def valid_adv(items, errors):
    assert len(items)==4 and all(t['valid'] for t in items)
    xs=[t['reward'] for t in items]
    mu=sum(xs)/4
    sd=sqrt(sum((x-mu)**2 for x in xs)/3)
    return [(x-mu)/(sd+1e-4) for x in xs]+[-1.]*len(errors)

def protect(tok):
    ids=set(tok.all_special_ids)|{tok.eos_token_id,tok.bos_token_id}
    for s in [*'0123456789{}[]():, ."-+_\\\n','input','ops','k','s','true','false','null',
              '{"','":','":[','":["','","','"],','"]}','],"',',"','": ',' "']:
        ids.update(tok.encode(s,add_special_tokens=False))
    return sorted(i for i in ids if i<len(tok))

@contextmanager
def drop(policy, seed, channels):
    """Use one IID mask per proposal batch. Never mask C, probes or optimizer logits."""
    import torch
    tok=policy.tokenizer
    net=policy.backend.llm.llm_engine.model_executor.driver_worker.model_runner.model
    keep=torch.rand(len(tok),generator=torch.Generator().manual_seed(seed)) < .85
    keep[protect(tok)]=True
    blocked=None
    calls=0
    def mask(module,args,logits):
        nonlocal blocked,calls
        if blocked is None:
            allow=torch.zeros(logits.shape[-1],dtype=torch.bool)
            n=min(len(allow),len(keep))
            allow[:n]=keep[:n]
            blocked=(~allow).to(logits.device)
        calls+=1
        return logits.masked_fill_(blocked,-torch.inf)
    hook=net.logits_processor.register_forward_hook(mask)
    try:
        yield keep.tolist()
    finally:
        hook.remove()
    assert calls>0, 'VD was not applied'
    channels['vd_calls']+=calls
    channels['vd_batches']+=1
    channels['vd_mask_'+str(seed)]=int(hashlib.sha256(keep.numpy().tobytes()).hexdigest()[:12],16)

def draws(policy, gens, mode, seed, numeric, channels):
    if mode=='E2':
        for g in gens:
            g.temperature=1.0
        channels['hot_samples']+=sum(g.n for g in gens)
    if mode!='E3' or numeric:
        return policy.generate(gens)
    with drop(policy,seed,channels) as keep:
        out=policy.generate(gens)
    if any(not keep[i] for batch in out for ids,_,_ in batch for i in ids):
        raise RuntimeError("masked token emitted")
    channels['vd_samples']+=sum(g.n for g in gens)
    return out

def score(path):
    """Effective number of operation sequences with complete mixed answers per training hour."""
    from pathlib import Path
    from collections import Counter
    d=Path(path)
    ok=json.loads((d/'PASS.json').read_bytes())
    assert ok['preemptions']==0 and ok['bench']=='crux' and ok['arm'] in ('E2','E3')
    counts=Counter()
    for i in range(1,4):
        r=json.loads((d/'rounds'/f'round-{i:06d}.json').read_bytes())
        assert r['arm']==ok['arm'] and r['train_preemptions']==0
        for b in r['sets']:
            if b['role']=='problem':
                for t in b['items']:
                    if t['complete_mixed']:
                        counts[r['band'],tuple(t['obj']['ops'])]+=1
    m=sum(counts.values())
    if not m:raise ValueError('no usable challenge in pilot')
    return dict(arm=ok['arm'], mixed=m, structures=len(counts),
                effective=m*m/sum(x*x for x in counts.values()),
                speed=ok['trial_qph'], score=m*m/sum(x*x for x in counts.values())*ok['trial_qph']/180)

if __name__=='__main__':
    import sys
    print(json.dumps(score(sys.argv[1])))
