"""Check all 500 absolute rounds, including the final partial cycle."""
import os,importlib
import paper29 as pp
import final_four as f4
for arm,k,expected in [('B1',1,51),('B16',16,216),('B40',40,464),('F4L4',4,84)]:
    os.environ['PAPER_ARM']=arm
    importlib.reload(pp)
    assert pp.START==(0 if arm=='F4L4' else 76)
    assert pp.MULTIPLIER==(4.0 if arm=='F4L4' else 1.0)
    active={i for i in range(1,501) if f4.update_b(i)}
    want=set(range(1,41))
    for r in range(77,501,40):
        want.update(range(r,min(r+k,501)))
    assert len(active)==expected and active==want
    assert all(f4.boundary(i)==((i in want)!=((i-1) in want)) for i in range(2,501))
    print(arm,expected,len(active)-40)
