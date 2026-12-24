"""CPU check of the production request path. No model, GPU, or remote calls."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys, hashlib, json
from runtime import Engine, SEED

def run(cap):
    engine = Engine.__new__(Engine)
    engine.limit_eval = True
    engine.vd_vote_seq, engine.train_seq = cap, 48
    engine.label, engine.epoch, engine.meter = 'solver-17', '42/', []
    config = NS(max_num_seqs=cap or 48)
    sched = NS(scheduler_config=config, num_cumulative_preemption=0)
    seen, encoded = [], []
    def encode(s, **kwargs):
        encoded.append(s)
        return list(s.encode())
    def gen(inp, params, use_tqdm):
        assert not use_tqdm and len(set(id(t['prompt_token_ids']) for t in inp))==len(inp)
        seen.append((config.max_num_seqs, inp, [vars(x) for x in params]))
        return [NS(outputs=[NS(text=str(x.seed),token_ids=[i],finish_reason='stop')
                            for i in range(x.n)]) for x in params]
    engine.tok=NS(encode=encode)
    engine.llm=NS(llm_engine=NS(scheduler=[sched]),generate=gen)
    prompts=['first','second','first']
    out=[]
    with patch.dict(sys.modules,{'vllm':NS(SamplingParams=NS)}):
        for name,n in [('generate',1),('vd-vote-generate',8),('regenerate',1),
                       ('vd-vote-regenerate',8),('solver',8),('test',1)]:
            if name=='test':engine.epoch='eval/'
            out.append(engine.gen(name,prompts,n,512,greedy=name=='test'))
            assert config.max_num_seqs==(cap or 48)
            key=hashlib.sha256(json.dumps([engine.label,engine.epoch+name,prompts,n,512,name=='test',SEED]).encode()).hexdigest()
            assert [p['seed'] for p in seen[-1][2]]==[int(key[:7],16)+i for i in range(3)]
        assert [z[0] for z in seen]==[48,cap or 48,48,cap or 48,48,24]
        assert len(encoded)==(13 if cap else 18)
        engine.llm.generate=lambda *a,**kw: (_ for _ in ()).throw(ValueError('fixture'))
        try: engine.gen('test',prompts,1,512,True)
        except ValueError: pass
        else: raise AssertionError('failed generation did not propagate')
        assert config.max_num_seqs==(cap or 48)
    return out,[z[1:] for z in seen]

if __name__=='__main__':
    assert run(None)==run(128)
    print('VD_VOTE_SEQ_OK')
