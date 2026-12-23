"""Match ABCD Direct update slots at the first crossing of 30k. Never select on answers."""
import random

SLOTS = dict(knights=12600, erdos=4580, crux=4548, omega6=5872)
BANDS = dict(knights=tuple(range(3,8)), crux=tuple("LSWD"),
             erdos=tuple((query,lo,hi) for query in ("diameter","triangles","components")
                         for lo,hi in ((6,11),(12,17),(18,22))),
             omega6=("gcd","factors","det","rank","linear2","polygon"))


def split(total, count, i):
    return total // count + int(i < total % count)


def schedule(bench, seed=17):
    """Per-band Bresenham allocation. Every band differs by at most one exposure."""
    bands = BANDS[bench]
    n = len(bands)
    slots = SLOTS[bench]
    rng = random.Random(seed)
    plan = []
    for epoch in range((slots+n-1)//n):
        batch = []
        for i, band in enumerate(bands):
            steps = split(slots,n,i)
            if epoch >= steps:
                continue
            total = split(30000,n,i)
            quota = (epoch+1)*total//steps - epoch*total//steps
            batch.append((band,quota))
        rng.shuffle(batch)
        plan.extend(batch)
    assert len(plan) == slots and sum(k for b,k in plan)==30000
    assert all(2<=k<=8 for b,k in plan)
    return plan
