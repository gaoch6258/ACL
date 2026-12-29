import os
from unittest.mock import patch
from rsi.policy.backend import training_limit,stream_batch,native_spans,Request
from grpo_bank import schedule, COUNTS
for arm in ('TTRL','EMPO','F4'):
    for bench in ('erdos','crux'):
        with patch.dict(os.environ,INA_ARM=arm,INA_BENCH=bench):
            limit=training_limit()
            assert limit==(5120 if bench=='erdos' and arm!='F4' else 4096)
            for greedy in (True,False):
                cap=4096 if greedy else limit
                req=Request([1]*(cap-1024),1 if greedy else 8,1024,greedy=greedy)
                spans=native_spans([req]*32,limit)
                assert spans==([(0,32)] if greedy else [(i,min(i+3,32)) for i in range(0,32,3)])
                req.prompt_ids.append(1)
                try:native_spans([req],limit)
                except ValueError:pass
                else:raise AssertionError("oversized request")
            if arm=='F4':
                assert stream_batch(12) and stream_batch(48) and not stream_batch(32)
                continue
            sizes=[len(x) for _,_,x in schedule(list(range(COUNTS[bench])),False)]
            assert sum(sizes)==30000 and all(map(stream_batch,sizes))
            assert not stream_batch(0) and not stream_batch(33)
            print(arm,bench,limit,sorted(set(sizes)),sum(sizes))
