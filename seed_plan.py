"""Independent F4 training replicas. Preserve the production s17 streams."""
import os
import re
import json
from pathlib import Path
from contextlib import contextmanager

def parse(raw):
    if not re.fullmatch(r'0|[1-9][0-9]{0,9}', raw) or int(raw)>2147483644:
        raise ValueError('INA_TRAIN_SEED must be an integer in [0,2147483644]')
    return int(raw)

TRAIN = parse(os.environ.get('INA_TRAIN_SEED','17'))
EVAL = 17

def role(i,rank=0):
    return TRAIN+i+10000*rank

def stream(legacy):
    # Preserve all within-round pairings, including the Knights name stream.
    return (legacy+(TRAIN-17)*1000003)%2147483647

@contextmanager
def evaluation(be,i,rank=0):
    saved=be.seed,be.calls
    try:
        be.seed,be.calls=EVAL+i+10000*rank,0
        yield
    finally:
        be.seed,be.calls=saved

def reserve(path,arm,bench,size):
    if TRAIN != 17 and arm not in ('F4','F4ND','F4SELF','F4ABS'):
        raise ValueError('unsupported replica arm')
    if arm not in ('F4','F4ND','F4SELF','F4ABS'):
        return
    home=Path(path)
    identity=dict(arm=arm,bench=bench,size=int(size),train=TRAIN,eval=EVAL)
    tag=home/'replica.json'
    if tag.exists():
        if json.loads(tag.read_text())!=identity:
            raise ValueError('replica directory belongs to a different run')
    else:
        if any((home/name).exists() for name in ('formal','trial','phase','PHASE')):
            raise ValueError('unmarked run: resume with its original release')
        with tag.open('x') as f:
            json.dump(identity,f,sort_keys=True)

if __name__=='__main__':
    import sys
    reserve(*sys.argv[1:])
