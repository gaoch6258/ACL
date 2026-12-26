"""Exercise both in-training checkpoints, failure paths and no separate trial."""
import json,os,tempfile
from pathlib import Path
from unittest.mock import patch
import higher,native_check
from field_budget import BANDS

def run(arm):
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'INA_H_SAMPLING':'E3'}):
        out=Path(tmp)/'formal'
        def put(n,x):
            p=out/n
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_text(json.dumps(x))
        meta=dict(arm=arm,config=dict(env=dict(name='erdos'),run=dict(eval_limit=0),policy=dict(prefix_caching=False)),
                  sources={},special=True,kv_blocks=6400)
        higher.meta_update(meta,True,out)
        assert not meta['trial_required'] and meta['acceptance_rounds']==[3,10]
        put('config.json',meta)
        put('zero.json',{'test':'mock'})
        put('capacity.json',dict(max_num_seqs=24,blocks=6400,max_model_len=4096,required=6168))
        ev=dict(questions=0,agents=dict(C=dict(total=296)),eval_max_seqs=24,eval_preemptions=0)
        put('evals.jsonl',ev)
        def validate(n):
            with patch.object(native_check,'verify',return_value='fixture'):
                return native_check.check(out,'erdos',arm,inline_round=n)
        def reject(n):
            try:validate(n)
            except AssertionError:return
            raise AssertionError('invalid report accepted')
        for i in range(1,11):
            ch=dict(vd_samples=10,vd_calls=2,h_json_edits=14,h_complete_mixed=8,**{f'vd_mask_{j}':j for j in range(4)})
            if arm in higher.FEEDBACK and i==10:ch.update(feedback_cells=48,feedback_source_round=1)
            sets=[dict(role='inspire',items=[dict(copy=False,adv=float(arm not in higher.NO_DELAY))]) for _ in range(3)]
            updates=[dict(norm=1,roles={role:1}) for role in ('inspire','problem','answer')]
            row=dict(arm=arm,questions=60*i,solver_samples=480,train_preemptions=0,future=[0]*12,distinct=30,
                     ranks=[dict(sec=460,updates=updates)],channels=ch,cuda_peak_allocated=1,cuda_peak_reserved=2,
                     band=BANDS['erdos'][(i-1)%9],stream=[dict(groups=n,peak=24,tokens=1,sec=1,refills=1) for n in (12,48)],
                     h_active=[True]*3,sets=sets)
            file=f'rounds/round-{i:06d}.json'
            put(file,row)
            if i in (3,10):
                assert validate(i)['groups']==i*60
                put(file,dict(row,train_preemptions=1))
                reject(i)
                put(file,row)
        if arm in higher.FEEDBACK:
            put(file,dict(row,channels=dict(ch,feedback_source_round=2)))
            reject(10)
            put(file,row)
        put('evals.jsonl',dict(ev,agents=dict(C=dict(total=32))))
        reject(10)
        print(arm,'R3 and R10 OK')

if __name__=='__main__':
    for arm in higher.ERDOS:run(arm)
