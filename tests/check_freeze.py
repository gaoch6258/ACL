import higher, explore, freeze_branch as fb, tempfile,json, random
from unittest.mock import patch
from types import SimpleNamespace as NS
from pathlib import Path
from verify_native import Stream,create,BaseKnights,Memory,cycle
from field_budget import BANDS

def exercise(b,arm,start):
    rng=random.Random(22)
    e=BaseKnights(None) if b=='knights' else create(b,None)
    e.grade=lambda x,y:NS(correct=rng.randrange(2),answer_key=1)
    def generate(policy,gens,mode,seed,numeric,c):
        if mode=='E3' and not numeric:
            c['vd_samples']+=1
            c['vd_calls']+=1
        return policy.generate(gens)
    mem=Memory()
    s=Stream()
    s.backend=NS(omega_stream=arm.startswith('F2'),calls=0)
    with tempfile.TemporaryDirectory() as d,patch.object(explore,'draws',generate):
        o=Path(d)
        (o/'rounds').mkdir()
        (o/'capacity.json').write_text(json.dumps(dict(max_num_seqs=24,blocks=6400,required=6168)))
        (o/'evals.jsonl').write_text(json.dumps(dict(eval_preemptions=0,eval_max_seqs=24)))
        meta=dict(arm=arm,config=dict(env=dict(name=b)),freeze_after=start,sampling='E3',sources={},delayed=arm in ('H1C','F2FB'))
        for i in range(start-len(BANDS[b])+1,start+11):
            samples,z=cycle(s,e,NS(world=1),i,lambda _:None,30000,mem,arm)
            if i<=start:continue
            a=higher.active(arm,i)
            assert a==(True,arm=="H1C",True)
            z.update(round=i,questions=i*60,h_active=a,h_frozen={} if arm=='H1C' else {1:'digest'},train_preemptions=0,
                     ranks=[dict(sec=80,updates=[dict(norm=int(k),frozen=not k) for k in a])],
                     stream=[dict(groups=n) for n in (12,48)])
            (o/f'rounds/round-{i:06d}.json').write_text(json.dumps(z))
            if i-start in (3,10):
                with patch('native_check.verify',return_value='verified'):
                    fb.check(o,meta,i)
        z['h_frozen'][1]='drift'
        (o/f'rounds/round-{i:06d}.json').write_text(json.dumps(z))
        with patch('native_check.verify',return_value='verified'):
            try:fb.check(o,meta,i)
            except AssertionError:pass
            else:raise RuntimeError('missed drift')
        print(b,arm,'ok',flush=True)
assert higher.active('F2FB',100)==(True,True,True)
for b in ('crux','knights','erdos'):exercise(b,'F2FB',100)
exercise('crux','F2NDFB',100)
exercise('crux','H2ND',40)
exercise('crux','H1C',40)
from coverage_credit import weighted
m=NS(completed_structures={('L',('reverse',)):8})
items=[dict(utility=.75,hits=2,valid=True,reference_similarity=0,copy=False,
            neighbors=[],obj=dict(ops=[op])) for op in ['reverse','sort']]
weighted(m,'L',items)
assert [t['utility'] for t in items]==[.75,.75]
assert [t['coverage_q'] for t in items]==[.25,.75]
assert items[1]['reward']>items[0]['reward']
