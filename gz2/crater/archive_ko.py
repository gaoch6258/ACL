"""Serialized asynchronous copies. Publish the persistent pointer after a verified copy."""
import json,os,shutil,hashlib,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
pool=ThreadPoolExecutor(max_workers=1)
pending=None
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for s in iter(lambda:f.read(2**20),b''):h.update(s)
    return h.hexdigest()
def deliver(src,root):
    root.mkdir(exist_ok=True,parents=True)
    target=root/src.name
    meta=json.loads((src/'meta.json').read_bytes())
    if set(meta['sizes'])!={'solver.pt','proposer.pt'} or any((src/n).stat().st_size!=k for n,k in meta['sizes'].items()):
        raise RuntimeError('incomplete checkpoint')
    sums={n:digest(src/n) for n in ['solver.pt','proposer.pt','meta.json']}
    with tempfile.TemporaryDirectory(dir=root) as d:
        tmp=Path(d)/target.name
        shutil.copytree(src,tmp)
        if any(digest(tmp/n)!=v for n,v in sums.items()):raise RuntimeError('checkpoint copy')
        (tmp/'sha256.json').write_text(json.dumps(sums))
        ptr=root/'latest.json'
        old=json.loads(ptr.read_text()) if ptr.exists() else None
        if old and old>target.name:raise RuntimeError('checkpoint regression')
        if target.exists():
            if old==target.name:
                if any(digest(target/n)!=v for n,v in sums.items()):raise RuntimeError('checkpoint conflict')
                return
            target.rename(root/('orphan-'+target.name+'-'+Path(d).name))
        tmp.rename(target)
        pointer=Path(d)/'pointer'
        pointer.write_text(json.dumps(target.name))
        os.replace(pointer,ptr)
        if old and old!=target.name and old.startswith('round-') and old[6:].isdigit() and (root/old).is_dir():
            shutil.rmtree(root/old)
    print('ARCHIVE_VERIFIED',target.name,flush=True)
def drain():
    global pending
    if pending is not None:
        pending.result()
        pending=None
def snapshot(obj,meta,root):
    drain()
    want='round-%06d'%meta['step']
    if (root/'latest.json').exists() and json.loads((root/'latest.json').read_text())==want:return
    global pending
    local=Path(os.environ['GZ_LOCAL'])/'ckpt'
    obj._snapshot_local(meta,local)
    pending=pool.submit(deliver,local/want,root)
