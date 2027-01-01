"""Fresh 24-sequence engine after training has exited. Commit a complete panel only."""
from pathlib import Path
import json,os,torch,sys
from runtime import OUT,Engine,save
from online import evaluation
from merge_only import merge
import online
assert os.environ['GB_Q23']=='4' and not os.getenv('Q23_COMPAT')
ck=OUT/'ckpt'
n=json.loads((ck/'latest.json').read_text())
meta=json.loads((ck/n/'meta.json').read_text())
q=meta['config']['q']
step=meta['config']['step']
assert meta['steps']['solver']>0 and n=='round-%06d'%step
e=Engine()
assert e.llm.llm_engine.scheduler_config.max_num_seqs==24
data=torch.load(ck/n/'solver.pt',weights_only=True,map_location='cpu')
merge(e.net,data['adapter'])
del data
e.label='solver-'+str(meta['steps']['solver'])
tmp=OUT/('eval-stage-'+n)
tmp.mkdir(exist_ok=False)
online.OUT=tmp
evaluation(e,'omega6',step,q)
for split,total in [('test_in',600),('test_out',300)]:
    proof=json.loads((tmp/'eval'/f'{step:06}-{split}.online24.json').read_text())
    assert proof['groups']==total and proof['preemptions']==0 and proof['limit']==24
assert json.loads((ck/'latest.json').read_text())==n
if '--check' not in sys.argv:
    (OUT/'eval').mkdir(exist_ok=True)
    for f in (tmp/'eval').iterdir():f.replace(OUT/'eval'/f.name)
    prior=OUT/'evals.jsonl'
    merged=tmp/'combined'
    merged.write_bytes((prior.read_bytes() if prior.exists() else b'')+(tmp/'evals.jsonl').read_bytes())
    merged.replace(prior)
save(tmp/'ok',dict(step=step,questions=q))
