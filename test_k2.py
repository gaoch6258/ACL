"""Offline, no training. Use a JSONL path and optionally a real local tokenizer directory."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import knights_k2 as k2
from field_base import BaseKnights
from rsi.envs._vendor import kk_score
from rsi.policy.policy import Policy, Gen
from rsi.policy.backend import Sample


class Tokenizer:
    def encode(self,s,add_special_tokens=False):
        return list(map(ord,s))
    def decode(self,ids):
        return ''.join(map(chr,ids))


def test_panel(path, tok, baseline):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '2219ffbe25488617a723d4c0e5c45dd19d46064e5e5679b578d8c13a85503831'
    sys.path.insert(0,str(baseline))
    sys.path.append(str(Path(__file__).with_name("octobase")))
    import contracts
    assert (baseline/'knights_k2.py').read_bytes()==Path(k2.__file__).read_bytes()
    env = BaseKnights(data_dir=str(path.parent))
    data=env.holdout('test')
    assert len(data)==500
    K,N=k2.tokens(tok)
    cnt=[0,0]
    errors=0
    h=hashlib.sha256()
    for t,line in zip(data,path.read_text().splitlines(),strict=True):
        p=env.solver_prompt(t)
        assert p==contracts.knight_input(json.loads(line)['question'])
        h.update(p.encode()+b'\0')
        names=k2.roster(p)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            key=kk_score.parse_solution_text_format(t.gold)
        assert names==tuple(key)
        ids=[K if key[n]=='knight' else N for n in names]
        out=k2.render(p,ids,tok)
        assert env.grade(t,out).correct and json.loads(contracts.identity(out))==key
        for i in range(len(names)):
            wrong=ids.copy()
            wrong[i]=N if wrong[i]==K else K
            assert not env.grade(t,k2.render(p,wrong,tok)).correct
            errors+=1
        for j,x in enumerate([K,N]):
            cnt[j]+=env.grade(t,k2.render(p,[x]*len(names),tok)).correct
    assert cnt==[37,23]
    for wrong in [[],ids[:-1],ids+[K],[-1]*len(ids)]:
        try:k2.render(p,wrong,tok)
        except ValueError:pass
        else:raise AssertionError('malformed accepted')
    q=contracts.puzzle({'A':'not B','B':'A or B'})
    assert len(k2.roster(contracts.knight_prompt(q)))==2
    prompts=[p,'unrelated']
    params=[SimpleNamespace(n=1,max_tokens=2048,temperature=0.,seed=17) for _ in prompts]
    k2.sampling(tok,prompts,params,SimpleNamespace)
    assert params[0].min_tokens==params[0].max_tokens==len(ids) and params[1].max_tokens==2048
    rows=[[dict(ids=ids,stop='length')],[dict(ids=[K],stop='length')]]
    k2.unpack(tok,prompts,rows)
    assert rows[0][0]['y']==out and rows[1][0]['stop']=='length'
    policy=object.__new__(Policy)
    policy.tokenizer=tok
    def fake(req):
        r,=req
        assert r.role_k2 and r.fixed_length==len(ids) and r.allowed_ids==[K,N]
        return [[Sample(ids,True)]]
    policy.backend=SimpleNamespace(generate=fake)
    assert policy.generate([Gen(p,1,2048,greedy=True)])==[[(ids,out,False)]]
    print('K2_CPU_PASS',baseline,dict(total=len(data),flips=errors,all_K=cnt[0],all_N=cnt[1],prompt_sha=h.hexdigest()))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('panel',type=Path)
    ap.add_argument('--model')
    ap.add_argument('--baseline',type=Path,default=Path(__file__).with_name('octobase'))
    a=ap.parse_args()
    tok=Tokenizer()
    if a.model:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    test_panel(a.panel,tok,a.baseline)
