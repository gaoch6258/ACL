"""Serial F4 extension. A and C retain indices 0 and 2 (including RNG)."""

import random, math, time
from collections import Counter
from difflib import SequenceMatcher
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
)
from final_three import ops
import final_four as f4


def steps(n):
    assert 3 <= n <= 6
    return [1, *range(3, n)]


def labels(n):
    return ["A", "B1", "C", *["B" + str(i - 1) for i in range(3, n)]]


def measure(x, y):
    a, b = [list(map(str, t["obj"]["ops"])) for t in (x, y)]
    m = SequenceMatcher(None, a, b, autojunk=False)
    changes = Counter()
    for op, i, j, k, l in m.get_opcodes():
        if op == "replace":
            z = min(j - i, l - k)
            changes[op] += z
            changes["insert"] += l - k - z
            changes["delete"] += j - i - z
        else:
            changes[op] += max(j - i, l - k)
    return dict(
        similarity=m.ratio(),
        edits=dict(changes),
        ops_len=len(b),
        unique_ops=len(ops(y["obj"])),
        parent_key=x["key"],
        same_key=x["key"] == y["key"],
    )


def cycle(policy, e, r, select, memory, n):
    bs = steps(n)
    band = BANDS["crux"][(r - 1) % len(BANDS["crux"])]
    topic = ("code_o", band)
    rng = random.Random(f"set-17-{r}")
    hist = [memory.refs(topic, rng) for _ in range(3)]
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
        if draft is not None:
            b.update(width=1, draft=draft["obj"])
            if not prior or draft is not prior[0]:
                anchors.append(draft)
            if i >= 3:
                b["goal"] += (
                    " Your attempts are on a reference problem. Revise the supplied draft using that experience."
                )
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
            "E3" if i else "standard",
            1700000 + 10 * r + offset,
        )
        assert all(len(j["items"]) == j.get("width", 4) for j in jobs)
        m = meter.setdefault(policy.phase, dict(reasons=Counter(), channels=Counter()))
        m["reasons"].update(why)
        m["channels"].update(channels)

    def solve(i, ts):
        phase(i, "solve")
        assert len(ts) == (48 if i == 2 else 12)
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
    drafts = [batch(1, k) for k in range(3)]
    propose(0, sources, "source", 0)
    propose(1, drafts, "draft", 1)
    order = random.Random(f"draft-order-17-{r}")
    for b in drafts:
        order.shuffle(b["items"])
    perms = [rng.sample(range(4), 4) for _ in range(3)]

    def control(level, k, c):
        return level[k][perms[k].index(c)]["items"][c]

    for depth, i in enumerate(bs):
        prev = levels[-1] if depth else None
        solve(
            i,
            [
                control(prev, k, c) if depth else sources[k]["items"][c]
                for k in range(3)
                for c in range(4)
            ],
        )
        level = []
        for k in range(3):
            j = (k + 1) % 3
            jobs = []
            for l, x in enumerate(sources[k]["items"]):
                for c, d in enumerate(drafts[j]["items"]):
                    if depth:
                        jobs.append(
                            batch(i, j, [control(prev, k, c)], prev[k][l]["items"][c])
                        )
                    else:
                        jobs.append(batch(i, j, [] if perms[k][l] == c else [x], d))
            propose(i, jobs, "edit", 2 + 3 * depth + k)
            rows = []
            for l, x in enumerate(sources[k]["items"]):
                cells = jobs[4 * l : 4 * l + 4]
                items = [z["items"][0] for z in cells]
                for c, t in enumerate(items):
                    d = drafts[j]["items"][c]
                    parent = prev[k][l]["items"][c] if depth else d
                    t.update(
                        col=c,
                        self_edit=c == perms[k][l],
                        draft_key=d["key"],
                        **measure(parent, t),
                    )
                    if depth:
                        assert t["self_edit"] == parent["self_edit"]
                        t["reference_key"] = control(prev, k, c)["key"]
                    if any(
                        sims(e.name, t, v)[2] or t["key"] == v["key"] for v in items[:c]
                    ):
                        t.update(copy=True, dup=True)
                rows.append(
                    dict(
                        i=i,
                        items=items,
                        errors=[z for cell in cells for z in cell["errors"]][:4],
                    )
                )
            level.append(rows)
        levels.append(level)
    top = levels[-1]
    solve(2, [t for panel in top for b in panel for t in b["items"]])
    assert len(seen) == 12 * n + 24 and len(samples[2]) == 384

    def train(b, k, l, terminal):
        i = b["i"]
        items = b["items"]
        errors = b["errors"]
        role = "problem" if i else "inspire"
        # Use terminal outcomes only for credit. Do not label unobserved intermediate solves.
        scores = [
            dict(
                t,
                utility=u["utility"],
                hits=u["hits"],
                neighbors=[
                    (h, sims(e.name, t, v)[0]) for h, v in enumerate(items) if h != j
                ],
            )
            for j, (t, u) in enumerate(zip(items, terminal))
        ]
        credit("A3", scores)
        if not i:
            ds = [t["future"] for t in items]
            scale = math.sqrt(getattr(memory, "future_ms", 0.25) + 1e-6)
            live = max(ds) - min(ds) > 1e-9
            adv = [
                -0.5 if t["copy"] else (d / scale if live else 0.0)
                for t, d in zip(items, ds)
            ] + [-1.0] * len(errors)
        else:
            rewards = [s["reward"] for s in scores] + [-1.0] * len(errors)
            mu = mean(rewards)
            sd = math.sqrt(sum((z - mu) ** 2 for z in rewards) / (len(rewards) - 1))
            adv = [(z - mu) / (sd + 1e-4) for z in rewards]
        for j, t in enumerate(items):
            t.update(adv=adv[j], reward=scores[j]["reward"] if i else t["future"])
            if i:
                t.update(
                    terminal_q=terminal[j]["utility"], terminal_hits=terminal[j]["hits"]
                )
        for (p, ids, allowed), a in zip(
            [t["seq"] for t in items] + errors, adv, strict=True
        ):
            samples[i].append(TrainSample(p, ids, a, 1 / len(adv), allowed, role))
        records.append(
            dict(
                chain=k,
                row=l,
                role=role,
                author=i,
                stage=labels(n)[i],
                trained_rejects=len(errors),
                items=[
                    {
                        a: v
                        for a, v in t.items()
                        if a not in ("seq", "prompt", "task", "sig", "neighbors")
                    }
                    for t in items
                ],
            )
        )

    future = []
    transfer = []
    for k, src in enumerate(sources):
        for l, x in enumerate(src["items"]):
            ids = [c for c in range(4) if c != perms[k][l]]
            x["treated"] = mean([top[k][l]["items"][c]["utility"] for c in ids])
            x["control"] = mean([control(top, k, c)["utility"] for c in ids])
            x["future"] = x["treated"] - x["control"]
            future.append(x["future"])
            for level in levels:
                train(level[k][l], k, l, top[k][l]["items"])
            for c in ids:
                novel = ops(x["obj"]) - ops(drafts[(k + 1) % 3]["items"][c]["obj"])
                transfer.append(
                    dict(
                        panel=k,
                        row=l,
                        col=c,
                        novel=sorted(novel),
                        inspired=[
                            sorted(novel & ops(z[k][l]["items"][c]["obj"]))
                            for z in levels
                        ],
                        control=[
                            sorted(novel & ops(control(z, k, c)["obj"])) for z in levels
                        ],
                    )
                )
        train(src, k, None, src["items"])
    memory.future_ms = 0.95 * getattr(memory, "future_ms", 0.25) + 0.05 * mean(
        [v * v for v in future]
    )
    for t in seen:
        s = t["sig"]
        memory.add(topic, (s[0], s[1]), (topic, s[2]), t["obj"], t["hits"], r)
    summary = {}
    for i in [0, *bs]:
        ts = [t for b in records if b["author"] == i for t in b["items"]]
        assert len(ts) == (48 if i else 12)
        mu = mean([t["reward"] for t in ts])
        summary[labels(n)[i]] = dict(
            reward=mu,
            variance=mean([(t["reward"] - mu) ** 2 for t in ts]),
            nonzero=sum(bool(t["adv"]) for t in ts),
            copies=sum(t["copy"] for t in ts),
            distinct=len({t["key"] for t in ts}),
            fallback=sum(t["attempt"] >= 2 for t in ts),
            structures=len({tuple(map(str, t["obj"]["ops"])) for t in ts}),
        )
    terminal = f4.summary(
        dict(
            sets=[b for b in records if b["author"] in (0, bs[-1])],
            h_D=mean(future),
            band=band,
        ),
        "crux",
        r,
    )
    return samples, dict(
        arm=f"N{n}",
        sets=records,
        band=band,
        solver_samples=len(seen) * 8,
        stages=summary,
        future=future,
        h_D=mean(future),
        f4=terminal,
        transfer=transfer,
        proposals=meter,
        permutations=perms,
        draft_only=[[t["obj"] for t in b["items"]] for b in drafts],
    )
