"""Synthetic, disposable fixtures. No jobs, storage API or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import copy,json
import torch
from diagnostics.keep_prefix import join,check_meta,R0,R10
from rsi.train.local_ckpt import LocalMirror,sha

def test(arm):
    with TemporaryDirectory() as tmp:
        home=Path(tmp)
        cache=home/'local'
        t=home/'trial'
        f=home/'formal'
        def write(p,x):
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(json.dumps(x) if not isinstance(x,str) else x)
        write(home/'phase','paused')
        write(home/'state','zero 0')
        a=dict(arm=arm,sources={'native_run.py':'16a438ca1fa69e82bea4ce8d6304d004cf601b48fadb6bc6e84f34cd8310f46e'},
            delayed=arm in ('H1','H5'),student_feedback=arm in ('H5','H0F'),h_start=0,sampling='E3',
            config=dict(env=dict(name='erdos'),name=f'native-{arm}-erdos-trial',
                        run=dict(eval_limit=32,question_budget=30000,eval_every_questions=1024)))
        b=copy.deepcopy(a)
        b['config']['name']=f'native-{arm}-erdos-formal'
        b['config']['run']['eval_limit']=0
        try:check_meta(a,dict(b,sampling='other'),arm)
        except AssertionError:pass
        else:raise AssertionError('accepted configuration drift')
        for folder,meta,r,name in [(t,a,10,R10),(f,b,0,R0)]:
            write(folder/'config.json',meta)
            ev=[dict(questions=q,agents=dict(C=dict(total=32 if r else 296)),round=q//60,eval_max_seqs=24,eval_preemptions=0)
                for q in ([0,600] if r else [0])]
            state=dict(meta=meta,actors=[dict(adapter=dict(p=torch.rand(5)),optimizer=dict(state={1:dict(m=torch.rand(3),step=10)},param_groups=[])) for _ in range(3)],
                rng=[dict(calls=[3,13,3])],digests=['A','B','C'],evals=ev,version=r,round=r,questions=r*60,pending=False,stale=0,
                memory=SimpleNamespace(h_feedback=dict.fromkeys(range(9))))
            mirror=LocalMirror(folder,cache/'ckpt',3)
            mirror.save(name,state)
            mirror.close()
        write(f/'evals.jsonl',ev[0])
        items=f/'assess/q000000/C/eval/000000-test.json'
        write(items,'synthetic')
        write(f/'zero.json',{'000000-test.json':sha(items)})
        pin=f/'pins/r0'
        write(pin/'READY.json',dict(arm=arm,round=0,sha256=sha(f/'ckpt'/R0)))
        (pin/'state.pt').write_bytes((f/'ckpt'/R0).read_bytes())
        feedback=48 if a['student_feedback'] else 0
        write(t/'PASS.json',dict(arm=arm,groups=600,preemptions=0,sources=a['sources'],trial_qph=450,min_qph=360,feedback=feedback,trial_sha256=sha(t/'ckpt'/R10)))
        for i in range(1,11):
            write(t/'rounds'/f'round-{i:06d}.json',dict(arm=arm,round=i,questions=i*60,h_stage=-1,h_active=[True]*3,
                channels=dict(feedback_cells=feedback if i==10 else 0),train_preemptions=0))
        report=join(home,cache,arm)
        assert report==join(home,cache,arm)
        assert (f/'ckpt/LATEST').read_text()==R10
        assert (f/'evals.jsonl').read_text()==json.dumps(ev[0])
        print(arm,'resume at 600, preserved formal R0, repeat safe')

if __name__=='__main__':
    for arm in ['H0','H1','H5','H0F']:test(arm)
