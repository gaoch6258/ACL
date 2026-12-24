"""CPU smoke test of the actual holdout entry point without importing CUDA."""
from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os, json, sys, runpy

with patch.dict(sys.modules, {"rsi.policy.policy": NS(Gen=lambda *args, **kwargs: args)}):
    ev = runpy.run_path('rsi/eval/holdout.py')['evaluate']
cfg = NS(max_num_seqs=256)
sched = NS(scheduler_config=cfg, num_cumulative_preemption=3)
seen = []
def generate(gens):
    seen.append(cfg.max_num_seqs)
    if mode == 'error':
        raise ValueError('test')
    if mode == 'kv':
        sched.num_cumulative_preemption += 1
    return [] if mode == 'short' else [[(0,'ok',False)] for g in gens]

policy = NS(backend=NS(llm=NS(llm_engine=NS(scheduler=[sched]))),
            render=str, generate=generate)
env = NS(holdout=lambda s: [NS(key=str(i)) for i in range(27)], solver_prompt=str,
         grade=lambda *a:NS(correct=True), name="test")
comm = NS(rank=0, world=1, all_gather=lambda x:[x], is_main=True)
for mode in ('ok','error','kv','short','legacy'):
    with TemporaryDirectory() as d, patch.dict(os.environ, INA_FIELD='0' if mode=='legacy' else '1', INA_SCHEME='independent'):
        path = Path(d)
        try:
            result = ev(env,policy,comm,['test'],128,path,42,1024)
        except (ValueError,RuntimeError) as e:
            assert (mode=='error' and str(e)=='test') or (mode in ('kv','short') and 'Unverified' in str(e))
            assert not (path/'evals.jsonl').exists()
        else:
            assert mode in ('ok','legacy') and result['test']==dict(correct=27,total=27,truncated=0)
            if mode=='ok':
                assert json.loads((path/'online24.jsonl').read_text())['preemptions']==0
        assert cfg.max_num_seqs==256 and seen[-1]==(256 if mode=='legacy' else 24)
print("PASS online24")
