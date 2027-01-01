import hashlib,os,shutil,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from runtime import OUT,save
pool=ThreadPoolExecutor(1)
pending=None
def local_root():return Path(os.environ['OCTO_CK'])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(4*1024**2),b''):h.update(x)
 return h.hexdigest()
def mirror(src):
 root=OUT/'ckpt'
 tmp=root/(src.name+'.partial')
 tmp.mkdir(parents=True,exist_ok=True)
 files={}
 for f in src.iterdir():
  assert f.is_file()
  shutil.copyfile(f,tmp/f.name)
  files[f.name]=sha(f)
  assert files[f.name]==sha(tmp/f.name)
 save(tmp/'sha256.json',files)
 dest=root/src.name
 if dest.exists():
  assert all(sha(dest/k)==v for k,v in files.items())
  shutil.rmtree(tmp)
 else:os.replace(tmp,dest)
 save(root/'latest.json',src.name)
 for d in (root,src.parent):
  for old in sorted(d.glob('round-??????'))[:-2]:
   if old.name<src.name:shutil.rmtree(old)
 print('MIRRORED',src.name,flush=True)
def drain():
 if pending:pending.result()
def publish(src):
 global pending
 drain()
 pending=pool.submit(mirror,src)
