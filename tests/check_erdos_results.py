"""Exercise the endpoint report on synthetic in-memory records and temporary files."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from diagnostics.erdos_results import ARMS, POINTS, read_run, summarize

def test():
    with TemporaryDirectory() as tmp:
        runs = {}
        for arm,delta in zip(ARMS,[0,1,5,8]):
            base=Path(tmp)/arm
            f=base/'formal'
            f.mkdir(parents=True)
            config=dict(arm=arm, sampling='E3',h_start=0,delayed=arm in ('H1','H5'),
                        student_feedback=arm in ('H0F','H5'), config=dict(env=dict(name='erdos'),policy={}),
                        erdos_sha256='synthetic',versions={},seeds=[17],sources={},train_max_seqs=24,eval_max_seqs=24)
            (f/'config.json').write_text(json.dumps(config))
            (f/'DONE').write_text(json.dumps(dict(round=500,questions=30000)))
            rows=[]
            for q in POINTS:
                r=q//60
                n=50+(delta if q else 0)
                records=[[i,i<n,False] for i in range(296)]
                out=f/'assess'/f'q{q:06}'/'C'/'eval'/f'{r:06}-test.json'
                out.parent.mkdir(parents=True)
                out.write_text(json.dumps(records))
                if q==0:
                    (f/'zero.json').write_text(json.dumps({out.name:hashlib.sha256(out.read_bytes()).hexdigest()}))
                rows.append(json.dumps(dict(questions=q,round=r,agents=dict(C=dict(total=296,correct=n,truncated=0)),
                                            eval_max_seqs=24,eval_preemptions=0)))
            path=f/'evals.jsonl'
            path.write_text('\n'.join(rows))
            runs[arm]=read_run(base,arm)
        report=summarize(runs)
        assert report['H1_minus_H0']['wins']==1 and report['H5_minus_H0F']['wins']==3
        assert abs(report['interaction_pp']['last5_pp']-200/296)<1e-10
        path.write_text('\n'.join(rows[:-1]))
        try:read_run(base,arm)
        except AssertionError:pass
        else:raise AssertionError('accepted partial results')
        print('matched endpoint and rejection passed',report['points'])

if __name__=='__main__': test()
