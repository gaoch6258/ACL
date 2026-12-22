import ina_tasks as tasks

"""Scheme A. Each window consumes a frontier descended from one seed."""

import random
from collections import Counter
from ina_core import MODES, compact, make, mean
from rsi.policy.learner import TrainSample

WIDTH = 7
BUDGET = 9 * (30000 // 9)
AGENTS = range(3)


def initial():
    return [{"id": "seed", "obj": {"input": [4, 1, 7, 2], "ops": ["reverse"]}}]


def schedule():
    consumed = 0
    width = 1
    while consumed < BUDGET:
        consumed += 9 * width
        width = min(3 * width, WIDTH, (BUDGET - consumed) // 9)
        yield consumed, width


PLAN = [(0, 1), *schedule()]


def compare(first, second, i, j):
    """i inspired b to write the second question. c graded both b questions."""
    b, c = (i + 1) % 3, (i + 2) % 3
    a = first[i, j]
    treated, control = second[b, j], first[b, j]
    assert a["author"] == i and a["solver"] == b
    assert treated["parent"] == a["id"]
    assert (
        treated["ancestor"] == control["ancestor"] == a["ancestor"] == control["parent"]
    )
    assert treated["author"] == control["author"] == b
    assert treated["solver"] == control["solver"] == c
    return treated["q"] - control["q"]


def cycle(policy, env, comm, round_no, select, remaining, frontier):
    from ina_core import sampler

    assert comm.world == 1
    consumed, n = PLAN[round_no - 1]
    after, width = PLAN[round_no]
    assert remaining == BUDGET - consumed and n == len(frontier)
    assert len({r["id"] for r in frontier}) == n
    modes = tasks.modes(env)
    mode, following = modes[(round_no - 1) % len(modes)], modes[round_no % len(modes)]
    slots = range(n)
    samples = [[] for _ in AGENTS]
    actions = [[] for _ in AGENTS]
    errors, diagnostics = Counter(), Counter()
    produce, solve = sampler(
        policy,
        env,
        comm,
        round_no,
        select,
        mode,
        samples,
        actions,
        errors,
        diagnostics,
        answers_per_agent=24 * n,
        window=True,
    )
    roots, first, second = {}, {}, {}

    def expand(agent, depth, inputs, dest):
        problems = {j: inputs[j] for j in slots}
        solve(agent, problems)
        groups = {(depth, j): (problems[j], [(agent, j)]) for j in slots}
        # Keep usable programs when the next phase requires eight test cases.
        out = produce(
            agent,
            groups,
            require_induction=depth == 2 and width > 0 and following == "code_f",
        )
        for j in slots:
            child = out[agent, j]
            child.update(
                id=f"{round_no}/{depth}/{agent}/{j}",
                ancestor=frontier[j]["id"],
                parent=problems[j]["id"],
            )
        dest.update(out)

    # All three see exactly the same x, with independent attempts and no access to peers' answers.
    for i in AGENTS:
        for j in slots:
            t = (
                make(env, compact(frontier[j]["obj"]), mode)
                if env.name == "crux"
                else tasks.problem(env, frontier[j]["obj"])
            )
            t.update(id=frontier[j]["id"], author=None)
            roots[i, j] = t
        expand(i, 1, [roots[i, j] for j in slots], first)
    for b in AGENTS:
        expand(b, 2, [first[(b - 1) % 3, j] for j in slots], second)
    for c in AGENTS:
        solve(c, {j: second[(c - 1) % 3, j] for j in slots})

    future = {(i, j): compare(first, second, i, j) for i in AGENTS for j in slots}
    for i in AGENTS:
        for d, level in [(1, first), (2, second)]:
            # Independent proposals share a baseline only with this adapter's proposals
            # of the same depth. Never subtract the mean of the delayed differences.
            batch = [a for a in actions[i] if a[0][0] == d]
            baseline = sum(0.1 + level[i, j]["q"] for j in slots) / len(batch)
            for (_, j), slot, prompt, ids in batch:
                adv = -baseline
                if slot is not None:
                    assert slot == (i, j)
                    adv += 0.1 + level[slot]["q"]
                    if d == 1:
                        adv += future[slot]
                samples[i].append(
                    TrainSample(
                        policy.encode(prompt),
                        ids,
                        adv,
                        0.25 / len(batch),
                        policy.allowed(tasks.proposal_root(env, mode, round_no).choice)
                        if mode == "polygon"
                        else None,
                        "problem",
                    )
                )

    # Select only evaluated grandchildren, without additional probes or a learned selector.
    pool = list(second.values())
    rng = random.Random(f"frontier/17/{round_no}")
    chosen = rng.sample(pool, width)
    next_frontier = [dict(id=t["id"], obj=t["obj"]) for t in chosen]

    def pack(t):
        return {
            k: t[k]
            for k in (
                "id",
                "parent",
                "ancestor",
                "obj",
                "key",
                "author",
                "solver",
                "hits",
                "q",
            )
            if k in t
        }

    groups = [*roots.values(), *first.values(), *second.values()]
    count = after - consumed
    assert len(groups) == count == 9 * n
    assert sum(len(ss) for ss in samples) == count * 8 + 6 * n + sum(errors.values())
    assert all(abs(sum(t.weight for t in ss) - 1) < 1e-6 for ss in samples)
    stats = dict(
        mode=mode,
        unique=count,
        solver_samples=8 * count,
        distinct=len({t["key"] for t in groups}),
        proposals=6 * n + sum(errors.values()),
        invalid=sum(errors.values()),
        reasons=dict(errors),
        induction=dict(diagnostics),
        mixed=sum(0 < t["hits"] < 8 for t in groups),
        mean_p=mean([t["hits"] / 8 for t in groups]),
        future=[mean([future[i, j] for j in slots]) for i in AGENTS],
        frontier=frontier,
        next_frontier=next_frontier,
        branches=[
            dict(
                ancestor=frontier[j]["id"],
                roots=[pack(roots[i, j]) for i in AGENTS],
                first=[pack(first[i, j]) for i in AGENTS],
                second=[pack(second[i, j]) for i in AGENTS],
                future=[future[i, j] for i in AGENTS],
            )
            for j in slots
        ],
    )
    return samples, stats
