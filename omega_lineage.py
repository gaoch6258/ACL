"""Paired OMEGA6 window experiments. No test data participates in parent choice."""
from contextlib import contextmanager
from statistics import fmean
import math
import os
from field_budget import BANDS

ORDER = BANDS["omega6"]
# Two fixed, valid training-only examples bootstrap each new family. Round 1
# retains the original single GCD seed. Thereafter use the latest offspring.
START = {
    "factors": [[2, 5, 7], [3, 3, 11, 13]],
    "det": [[[2, 1], [-3, 5]], [[1, 2, 0], [0, 4, 3], [1, 0, 2]]],
    "rank": [[[1, 2, 3], [2, 4, 6], [1, 0, 1]], [[1, 2], [3, 4]]],
    "linear2": [[[[2, 1], [1, 3]], [2, 6]], [[[3, 1], [-2, 2]], [-1, 3]]],
    "polygon": [["fixed", "RBRRBB", 2], ["max", "RBBRBRB"]],
}


def version():
    v = os.environ.get("INA_OMEGA_VERSION")
    if v not in (None, "v2", "v3"):
        raise ValueError("unknown OMEGA6 experiment")
    return v


def advance(memory, r, band, roots, pool, rng, remaining):
    if r == 1:
        memory.family_parents = {}
    bank = memory.family_parents
    assert band == ORDER[(r-1) % 6]
    assert all(x[0] == band for x in roots)
    assert len(roots) == (1 if r == 1 else 2)
    if r > 6:
        assert bank[band] == (r-6, roots)
    elif r > 1:
        assert roots == [[band, x] for x in START[band]]
    children = [x["obj"] for x in rng.sample(pool, 2)]
    assert all(x[0] == band for x in children)
    bank[band] = (r, children)
    nxt = ORDER[r % 6]
    if not remaining:
        frontier = []
    elif nxt in bank:
        source, frontier = bank[nxt]
        assert source == r-5
    else:
        frontier = [[nxt, x] for x in START[nxt]]
    return frontier, dict(version=version(), source_round=max(0, r-6), selected=children)


@contextmanager
def eval_only(policy):
    """Synchronous V0, TP=1. Keep the training scheduler untouched outside evaluation."""
    sched, = policy.backend.llm.llm_engine.scheduler
    sc = sched.scheduler_config
    before = sched.num_cumulative_preemption
    old = sc.max_num_seqs
    assert old >= 24
    meta = dict(eval_max_seqs=24, train_max_seqs=old)
    try:
        sc.max_num_seqs = 24
        yield meta
    finally:
        sc.max_num_seqs = old
    meta["eval_preemptions"] = sched.num_cumulative_preemption - before
    assert meta["eval_preemptions"] == 0, meta


def validate(rows, arm):
    """Recompute the applied rewards and trace parents through the checkpoint boundary."""
    distinguish = 0
    for idx, z in enumerate(rows):
        r = idx+1
        h = z["lineage"]
        assert z["round"] == r and h["version"] == arm
        assert h["source_round"] == max(0, r-6)
        roots = [t["obj"] for t in z["roots"][0]]
        assert len(roots) == (1 if r == 1 else 2)
        assert all(x[0] == z["band"] for x in roots)
        assert len(z["roots"]) == 3
        assert all([t["obj"] for t in g] == roots for g in z["roots"])
        if r > 1:
            assert rows[idx-1]["next_frontier"] == roots
        if r > 6:
            assert roots == rows[idx-6]["lineage"]["selected"]
        blocks = {(b["author"], b["slot"], b["depth"]): b for b in z["sets"]}
        assert len(blocks) == len(z["sets"]) == 6*len(roots)
        pool = [t["obj"] for b in z["sets"] if b["depth"] == 2 for t in b["items"]]
        assert len(h["selected"]) == 2
        for child in h["selected"]:
            pool.remove(child)
        actual = []
        for (i, j, depth), b in blocks.items():
            assert len(b["items"]) == 4
            assert all(t["q"] == t["hits"]*(8-t["hits"])/16 for t in b["items"])
            if depth != 1:
                assert b["future"] == [0.]*4
                continue
            author = (i+1)%3
            control, treated = (blocks[author, j, k]["items"] for k in (1, 2))
            assert all(t["solver"] == (i+2)%3 for t in control+treated)
            def diff(field):
                return fmean(t[field] for t in treated) - fmean(t[field] for t in control)
            dq, dr = diff("q"), diff("reward")
            distinguish += abs(dq-dr)>1e-9
            expected = dq if arm == "v3" else dr
            assert all(math.isclose(x, expected, abs_tol=1e-10) for x in b["future"])
            actual.extend(b["future"])
            rewards = [t["reward"] for t in b["items"]] + [-1.] * b["trained_rejects"]
            m = fmean(rewards)
            s = math.sqrt(sum((x-m)**2 for x in rewards)/(len(rewards)-1))
            for t in b["items"]:
                local = (t["reward"]-m)/(s+1e-4) if s>1e-9 else 0.
                assert math.isclose(t["adv"], local+expected, abs_tol=1e-8)
        assert actual == z["future"]
    assert distinguish > 0
