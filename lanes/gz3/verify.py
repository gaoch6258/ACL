import torch,hashlib,json,sys,shutil,tempfile
from pathlib import Path
torch.set_num_threads(1)
src,dst=map(Path,sys.argv[1:3]);ck=src/'ckpt';name=json.loads((ck/'latest.json').read_text())
assert max((src/'rounds').glob('round-*.json')).stem==name
p=ck/name;meta=json.loads((p/'meta.json').read_bytes());row=json.loads((src/'rounds'/(name+'.json')).read_bytes())
assert row['round']==meta['config']['step'] and row['questions']==meta['config']['q'] and row['updates']==meta['steps'] and set(meta['sizes'])=={'solver.pt','proposer.pt'}
dst.mkdir(exist_ok=True,parents=True)
with tempfile.TemporaryDirectory(dir=dst) as t:
 d=Path(t)/name;shutil.copytree(p,d);hs={}
 for f in ['meta.json','solver.pt','proposer.pt']:
  sha=lambda path:hashlib.sha256((path/f).read_bytes()).hexdigest()
  hs[f]=sha(d);assert hs[f]==sha(p)
  if f=='meta.json':continue
  assert (d/f).stat().st_size==meta['sizes'][f]
  x=torch.load(d/f,map_location='cpu',weights_only=True);o=x['optimizer']['state']
  assert o and len(o)==len(x['adapter']) and all(torch.isfinite(y).all() for y in x['adapter'].values())
  assert all(int(y['step'])==meta['steps'][f[:-3]] and all(torch.isfinite(y[k]).all() for k in ('exp_avg','exp_avg_sq')) for y in o.values())
 (d/'verified.json').write_text(json.dumps(hs))
 if (dst/name).exists():assert json.loads((dst/name/'verified.json').read_text())==hs
 else:d.rename(dst/name)
 print('VERIFIED',name,row['questions'],row['updates'])
