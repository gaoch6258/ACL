import gzip, tempfile, json, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from rsi.core.config import load
from rsi.envs import make_env
from rsi.eval.holdout import evaluate
from rsi.policy.backend import FakeBackend
from rsi.policy.policy import Policy
from rsi.testing import CharTokenizer, FakeLearner, ThreadComm, script
from rsi.train.trainer import Trainer
from collections import Counter
def test(name, expected, world):
    cfg = load('configs/mt_o1_'+name+'.yaml')
    cfg.value.scorers=['learnability','direct_miss']
    cfg.solve.probes=[dict(name='direct',n=4,mixed_only=True,separate_rng=True)]
    cfg.run.question_budget=60000
    board={}
    def rank(i):
        comm=ThreadComm(i,world,board)
        env=make_env(cfg.env.name,cfg.env.family,cfg.env.data_dir,**cfg.env.options)
        learner=FakeLearner()
        p=Policy(cfg.policy,seed=17+i,learner=learner,backend=FakeBackend(script(),17+i),tokenizer=CharTokenizer())
        try:
            t=Trainer(cfg,env,p,comm,folder)
            ev=evaluate(env,p,comm,cfg.run.eval_splits,t.max_tokens,folder,0,0,archive=True)
            for split,count in zip(cfg.run.eval_splits,expected):
                assert ev[split]['total']==count
            r=t.step()
            assert learner.steps==4
            if i==0:
                assert len(r['trees'])==4 and r['solver_samples']==8*r['unique']
                if name=='omega6':assert len(set(r['root_families']))==4
                for split,count in zip(cfg.run.eval_splits,expected):
                    with gzip.open(folder/'eval'/f'000000-{split}.answers.jsonl.gz') as f:assert len(list(f))==count
            t.save()
            assert t.resume()
            t.questions=59999
            if name=='omega6':
                t.key_counts=Counter({f+':test':10000-(j==0) for j,f in enumerate(env.families)})
            tail=t.step()
            assert t.questions<=60000
            if not i:print(name,world,expected,r['unique'],r['solver_samples'],tail['proposals'],flush=True)
            return t.questions
        finally:p.close()
    with tempfile.TemporaryDirectory() as dest, ThreadPoolExecutor(world) as pool:
        folder=Path(dest)
        assert len(set(pool.map(rank,range(world))))==1
if __name__=='__main__':
    for name,counts in [('crux',[800]),('knights',[500]),('erdos',[296]),('omega6',[600,300])]:
        test(name,counts,2)
        test(name,counts,1)
