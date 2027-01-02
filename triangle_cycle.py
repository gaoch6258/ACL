"""Fixed-width counterfactual continuations. Agent 2 is always the final Solver."""

import math
import final_two
from final_three import name_seed
import random
from collections import Counter
from types import SimpleNamespace
from native_cycle import (
    BANDS,
    mean,
    Gen,
    TrainSample,
    fill,
    quality,
    credit,
    signature,
    sims,
    GOAL,
    last_tag,
    cycle as f4_cycle,
)
from depth_cycle import labels, steps


def widths(n):
    return {3: [12, 48], 4: [12, 36, 48], 5: [12, 24, 36, 48], 6: [12, 21, 30, 39, 48]}[
        n
    ]


def routes(n, rng):
    """Cell value is the first author of a path. Zero denotes a full path."""
    order = rng.sample(range(4), 4)
    offsets = rng.sample(range(1, 4), 3)
    if n == 6:
        omitted = rng.sample(range(1, 5), 4)
    plan = {}
    for col in range(4):
        cuts = list(range(1, n - 1))
        if n == 6:
            cuts.remove(omitted[col])
            rng.shuffle(cuts)
        for j, off in enumerate([0] + offsets):
            plan[order[(col + off) % 4], col] = cuts[j - 1] if 0 < j <= len(cuts) else 0
    assert all(
        sum(plan[i, c] == 0 for c in range(4)) == max(1, 6 - n) for i in range(4)
    )
    return dict(sorted(plan.items()))


def cycle(policy, e, r, select, memory, n):
    if n == 3:
        return f4_cycle(
            policy, e, SimpleNamespace(world=1), r, select, 30000, memory, "F4"
        )
    assert e.name in ("crux", "erdos", "knights", "omega6") and n in (4, 5, 6)
    bs = steps(n)
    tags = labels(n)
    band = BANDS[e.name][(r - 1) % len(BANDS[e.name])]
    topic = ("code_o" if e.name == "crux" else band if e.name == "omega6" else e.name, band)
    rng = random.Random(f"set-17-{r}")
    hist = [memory.refs(topic, rng) for _ in range(3)]
    plans = [routes(n, rng) for _ in range(3)]
    records, seen, levels = [], [], []
    samples = [[] for _ in range(n)]
    meter = {}

    def phase(i, tag):
        select(i)
        policy.phase = labels(n)[i] + "/" + tag

    def batch(i, slot, prior=(), draft=None):
        refs = hist[slot]
        anchors = [
            dict(obj=x["obj"], sig=signature(e.name, x["obj"])) for x in refs
        ] + list(prior)
        b = dict(
            i=i,
            prior=list(prior),
            refs=refs,
            anchors=anchors,
            items=[],
            errors=[],
            goal=GOAL,
        )
        if e.name == "knights":
            b["name_seed"] = 180000 + 24 * r + 4 * i + slot
        if draft is not None:
            if e.name == "omega6":
                b.update(target=draft["target"], structural=True)
            b.update(width=1, draft=draft["obj"])
            if not prior or draft is not prior[0]:
                anchors.append(draft)
        return b

    def propose(i, jobs, tag, offset):
        phase(i, tag)
        why, channels = Counter(), Counter()
        fill(
            policy,
            e,
            *topic,
            i,
            jobs,
            why,
            channels,
            "E3" if i and e.name in ("crux", "knights") else "standard",
            1700000 + 32 * r + offset,
        )
        assert all(len(j["items"]) == j.get("width", 4) for j in jobs)
        m = meter.setdefault(policy.phase, dict(reasons=Counter(), channels=Counter()))
        m["reasons"].update(why)
        m["channels"].update(channels)

    def solve(i, ts):
        phase(i, "solve")
        assert len(ts) == widths(n)[(bs + [2]).index(i)]
        req = [Gen(policy.render(t["prompt"]), 8, e.solver_max_tokens) for t in ts]
        for t, g, ans in zip(ts, req, policy.generate(req), strict=True):
            assert len(ans) == 8 and "solver" not in t and all(a[0] for a in ans)
            vs = []
            exp = Counter()
            for ids, s, tr in ans:
                try:
                    v = int(e.grade(t["task"], s).correct)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    v = 0
                vs.append(v)
                x = last_tag(s) or (s.strip().splitlines() or [""])[-1]
                exp[(x[:64].replace("<", "[").replace(">", "]"), v)] += 1
            h = sum(vs)
            p = h / 8
            if i == 2:
                prompt = policy.encode(g.prompt)
                sd = math.sqrt(8 * p * (1 - p) / 7)
                for (ids, _, _), v in zip(ans, vs):
                    samples[i].append(
                        TrainSample(
                            prompt, ids, (v - p) / (sd + 1e-4), 1 / 384, None, "answer"
                        )
                    )
            done = [v for v, a in zip(vs, ans) if not a[2]]
            t.update(
                hits=h,
                solver=i,
                raw_q=quality(h),
                utility=quality(h),
                truncated=8 - len(done),
                complete_mixed=0 < sum(done) < len(done),
                complete_hits=sum(done),
                experience=[[x, bool(v), k] for (x, v), k in exp.most_common()],
            )
            seen.append(t)

    sources = [batch(0, k) for k in range(3)]
    propose(0, sources, "source", 0)
    # Each layer commits its own draft before seeing any incoming experience.
    drafts = {}
    for d, i in enumerate(bs, 1):
        drafts[d] = [batch(i, k) for k in range(3)]
        if e.name == "knights":
            final_two.seed(memory, topic, drafts[d], r)
        propose(i, drafts[d], "draft", d)
        order = random.Random(f"triangle-order-17-{r}-{d}")
        for b in drafts[d]:
            order.shuffle(b["items"])
    solve(bs[0], [t for b in sources for t in b["items"]])
    for d, i in enumerate(bs, 1):
        layer = []
        for k, plan in enumerate(plans):
            slot = (k + d) % 3
            jobs = {}
            for (row, c), start in plan.items():
                if start > d:
                    continue
                if start == d:
                    prior = []
                else:
                    parent = (
                        sources[k]["items"][row] if d == 1 else levels[-1][k][row, c]
                    )
                    assert parent["solver"] == i and "experience" in parent
                    prior = [parent]
                jobs[row, c] = batch(i, slot, prior, drafts[d][slot]["items"][c])
                if e.name == "knights":
                    jobs[row, c]["name_seed"] = name_seed(r, k, c)
            propose(i, list(jobs.values()), "edit", 5 + 3 * d + k)
            cells = {}
            for (row, c), job in jobs.items():
                (t,) = job["items"]
                if e.name == "omega6":
                    assert t["target"] == drafts[d][slot]["items"][c]["target"]
                if e.name == "knights":
                    assert t["name_seed"] == name_seed(r, k, c)
                t.update(
                    row=row,
                    col=c,
                    start=plan[row, c],
                    self_edit=plan[row, c] == d,
                    draft_key=drafts[d][slot]["items"][c]["key"],
                    parent_key=job["prior"][0]["key"] if job["prior"] else None,
                    rejected=job["errors"],
                )
                if any(
                    t["key"] == u["key"] or sims(e.name, t, u)[2]
                    for (l, _), u in cells.items()
                    if l == row
                ):
                    t.update(copy=True, dup=True)
                cells[row, c] = t
            layer.append(cells)
        levels.append(layer)
        solve(bs[d] if d < len(bs) else 2, [t for z in layer for t in z.values()])
    if e.name == "knights":
        # The prior terminal panel supplies the same replay pool to each Trainer.
        panels = [
            [dict(items=[cells[row, c] for c in range(4)]) for row in range(4)]
            for cells in levels[-1]
        ]
        final_two.remember(memory, topic, panels, r)
    assert len(seen) == sum(widths(n)) and len(samples[2]) == 384
    # Every contrast uses the same final Solver, same column and same downstream drafts.
    rms = getattr(memory, "triangle_ms", {})
    sums = {i: [] for i in [0] + bs[:-1]}
    checks = Counter()

    def train(i, k, row, items, errors):
        final = i == bs[-1]
        role = "problem" if final else "inspire"
        if final:
            for j, t in enumerate(items):
                t["neighbors"] = [
                    (h, sims(e.name, t, v)[0]) for h, v in enumerate(items) if h != j
                ]
            credit("A3", items)
            rewards = [t["reward"] for t in items] + [-1.0] * len(errors)
            mu = mean(rewards)
            sd = math.sqrt(sum((v - mu) ** 2 for v in rewards) / (len(rewards) - 1))
            adv = [(v - mu) / (sd + 1e-4) for v in rewards]
        else:
            ds = [t["future"] for t in items if t["future"] is not None]
            sums[i].extend(ds)
            scale = math.sqrt(rms.get(i, 0.25) + 1e-6)
            live = bool(ds) and max(ds) - min(ds) > 1e-9
            adv = []
            for t in items:
                t["reward"] = t["future"]
                adv.append(
                    -0.5
                    if t["copy"]
                    else (
                        t["future"] / scale if live and t["future"] is not None else 0.0
                    )
                )
            adv.extend([-1.0] * len(errors))
        for j, t in enumerate(items):
            t["adv"] = adv[j]
        for (p, ids, allowed), a in zip(
            [t["seq"] for t in items] + errors, adv, strict=True
        ):
            samples[i].append(TrainSample(p, ids, a, 1 / len(adv), allowed, role))
        records.append(
            dict(
                chain=k,
                row=row,
                role=role,
                author=i,
                stage=tags[i],
                trained_rejects=len(errors),
                items=[
                    {
                        a: v
                        for a, v in t.items()
                        if a
                        not in (
                            "seq",
                            "prompt",
                            "task",
                            "sig",
                            "neighbors",
                            "rejected",
                            "experience",
                        )
                    }
                    for t in items
                ],
            )
        )

    for k, plan in enumerate(plans):
        top = levels[-1][k]
        baseline = {
            (start, c): top[l, c]["utility"] for (l, c), start in plan.items() if start
        }

        def contrast(d, l, c):
            start = plan[l, c]
            assert start <= d
            q = top[l, c]["utility"]
            base = baseline.get((d + 1, c))
            # Conditional on a retained non-root cut, one of the other three
            # cuts is omitted, versus one of four for a complete path.
            pi = 1.0 if n < 6 else (2 / 3 if start else 3 / 4)
            checks[
                tags[([0] + bs)[d]] + ("_paired" if base is not None else "_skipped")
            ] += 1
            return dict(
                col=c,
                terminal_q=q,
                control=base,
                propensity=pi,
                future=None if base is None else (q - base) / pi,
            )

        for l, x in enumerate(sources[k]["items"]):
            pairs = [contrast(0, l, c) for c in range(4) if plan[l, c] == 0]
            matched = [p["future"] for p in pairs if p["future"] is not None]
            x.update(pairs=pairs, future=sum(matched) / len(pairs) if matched else None)
        train(0, k, None, sources[k]["items"], sources[k]["errors"])
        for d, i in enumerate(bs, 1):
            cells = levels[d - 1][k]
            for (l, c), t in cells.items():
                if d < len(bs):
                    t.update(contrast(d, l, c))
                else:
                    t["terminal_q"] = t["utility"]
            # Early layers can contain only one cell per row. Gate tied
            # contrasts across the panel, not across singleton rows.
            groups = (
                [(None, list(cells.values()))]
                if d < len(bs)
                else [(l, [cells[l, c] for c in range(4)]) for l in range(4)]
            )
            for l, items in groups:
                train(i, k, l, items, [err for t in items for err in t["rejected"]][:4])
    memory.triangle_ms = {
        i: 0.95 * rms.get(i, 0.25) + 0.05 * mean([x * x for x in xs])
        for i, xs in sums.items()
    }
    for t in seen:
        s = t["sig"]
        memory.add(topic, (s[0], s[1]), (topic, s[2]), t["obj"], t["hits"], r)
    assert [len(sums[i]) for i in [0] + bs[:-1]] == {
        4: [12, 36],
        5: [12, 24, 36],
        6: [9, 15, 21, 27],
    }[n]
    return samples, dict(
        arm=f"T{n}",
        sets=records,
        band=band,
        solver_samples=8 * len(seen),
        proposals=meter,
        coverage=dict(checks),
        rms_state=memory.triangle_ms,
        routes=[[[p[l, c] for c in range(4)] for l in range(4)] for p in plans],
        drafts={
            d: [[t["obj"] for t in b["items"]] for b in ds] for d, ds in drafts.items()
        },
    )
