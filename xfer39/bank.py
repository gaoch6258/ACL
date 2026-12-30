"""Produce a sealed bank of source questions. No answers or weights are exchanged."""
import sys,time
from pathlib import Path
import native_run as nr
from shared import Runtime,SEEDS,stable,digest,refs,band,read,path,progress,sha

def run(label,formal,root):
    d=root/('bank-'+label)
    progress(d,'loading',0,144,0)
    x=Runtime(label,formal,d)
    ident=digest([x.ident,sha(Path(__file__))])
    stable(d/'producer.json',dict(identity=ident))
    seconds=0
    files={}
    for s in SEEDS:
        for i in range(48):
            p=path(d,s,i)
            if not p.exists():
                start=time.monotonic()
                hist=refs(x.memory,s,i)
                items,stats=x.fill(i,0,[(h,None,None) for h in hist],(s,i,'source'))
                nr.atomic(p,dict(identity=ident,label=label,seed=s,index=i,band=band(i),
                    items=items,stats=stats,seconds=time.monotonic()-start))
            z=read(p)
            assert (z['identity'],z['seed'],z['index'],z['band'],len(z['items']))==(ident,s,i,band(i),12)
            files[str(p.relative_to(d))]=sha(p)
            seconds+=z['seconds']
            progress(d,'running',len(files),144,seconds,seed=s,block=i+1)
    assert len(files)==144
    stable(d/'complete.json',dict(files=files,identity=ident,label=label))
    progress(d,'done',144,144,seconds)
    x.pol.close()
if __name__=='__main__':run(sys.argv[1],*map(Path,sys.argv[2:]))
