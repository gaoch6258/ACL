"""Read-only, pre-specified analysis of a complete four-arm experiment."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ARMS = ('H0', 'H1', 'H0F', 'H5')
POINTS = [0] + [q for q in range(60,30001,60) if q//1024 != (q-60)//1024 or q==30000]


def read_run(folder, arm):
    f = folder / 'formal'
    assert json.loads((f/'DONE').read_bytes()) == dict(round=500, questions=30000)
    meta = json.loads((f/'config.json').read_bytes())
    assert meta['arm']==arm and meta['sampling']=='E3' and meta['h_start']==0
    assert meta['delayed']==(arm in ('H1','H5')) and meta['student_feedback']==(arm in ('H0F','H5'))
    assert meta['config']['env']['name']=='erdos'
    rows = [json.loads(s) for s in (f/'evals.jsonl').read_text().splitlines()]
    assert [r['questions'] for r in rows]==POINTS
    counts, final, identifiers = [], {}, None
    for q, r in zip(POINTS, rows):
        assert r['round']*60==q and r['eval_max_seqs']==24 and r['eval_preemptions']==0
        assert set(r['agents'])=={'C'}
        data = f/'assess'/f'q{q:06d}'/'C'/'eval'/f'{r["round"]:06d}-test.json'
        items = json.loads(data.read_bytes())
        assert len(items)==len({x[0] for x in items})==296
        assert all(type(hit)==type(cut)==bool for _,hit,cut in items)
        if q==0:
            identifiers = [x[0] for x in items]
            assert json.loads((f/'zero.json').read_bytes())=={data.name:hashlib.sha256(data.read_bytes()).hexdigest()}
            zero = items
        assert identifiers==[x[0] for x in items]
        counts.append(sum(hit for _,hit,_ in items))
        assert r['agents']['C']==dict(total=296, correct=counts[-1], truncated=sum(cut for _,_,cut in items))
        if q==30000:
            final = {key:hit for key,hit,_ in items}
    equal = {k:meta[k] for k in ('erdos_sha256','versions','seeds','sources','train_max_seqs','eval_max_seqs')}
    return (equal,meta['config']['policy'],zero), counts, final


def summarize(runs):
    assert all(runs[a][0]==runs['H0'][0] for a in ARMS)
    scores = {a:dict(last5_pct=100*mean(runs[a][1][-5:])/296, final_pct=100*runs[a][1][-1]/296) for a in ARMS}
    def contrast(on,off):
        a,b = runs[on][2],runs[off][2]
        assert a.keys()==b.keys()
        wins=sum(a[k] and not b[k] for k in a)
        losses=sum(b[k] and not a[k] for k in a)
        return dict(last5_pp=scores[on]['last5_pct']-scores[off]['last5_pct'],
                    final_pp=100*(wins-losses)/296,wins=wins,losses=losses,ties=296-wins-losses)
    off,on = contrast('H1','H0'),contrast('H5','H0F')
    return dict(points=POINTS[-5:],C=scores,H1_minus_H0=off,H5_minus_H0F=on,
                interaction_pp={k:on[k]-off[k] for k in ('last5_pp','final_pp')},
                scope='one seed, feedback assigned by host')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5, 'Provide 4 run roots in order H0 H1 H0F H5'
    print(json.dumps(summarize({a:read_run(Path(p),a) for a,p in zip(ARMS,sys.argv[1:])}),indent=2))
