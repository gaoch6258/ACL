"""Patch only an offline copy of a legacy runner's arms.py."""
from pathlib import Path
import sys

def fix(src):
    old = 'scores=[x-y for x,y in zip(scores,cluster_share(qs))]'
    new = '''penalties=cluster_share(qs)
    assert set(penalties)==set(range(len(scores)))
    scores=[x-penalties[i] for i,x in enumerate(scores)]'''
    assert src.count(old)==1
    out=src.replace(old,new)
    compile(out,'arms.py','exec')
    return out

if __name__=='__main__':
    source,copy=map(Path,sys.argv[1:])
    with copy.open('x') as target:
        target.write(fix(source.read_text()))

