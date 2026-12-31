"""The learner sees frozen A->B->C batches. Only completed rounds enter memory."""

import json, random, math
from collections import Counter
from rsi.policy.policy import Gen
from rsi.core.types import Choice
from set_env import parse_trip_code
from rsi.policy.learner import TrainSample
from rsi.envs.base import last_tag, last_boxed_int
import ina_core as core
from ina_core import compact, mean
from set_credit import credit, quality
from set_env import build, signature, sims, mode_at, SEED, parse_trip_line
from set_prompts import prompt, CR, MATH

AG = range(3)
WIDTH = 4


def initial(e):
    return [SEED[e.name]]


def plan(window, r):
    # 27 G8 groups per set window: three solves of x plus 12 first and 12 second.
    return (27 * (2 * r - 1) if r else 0) if window else 60 * r


def split_ids(policy, ids):
    """Never retokenize a completion. Newline tokens stay with the preceding item."""
    start = 0
    prev = 0
    for k, tok in enumerate(ids):
        if "\n" not in token_text(policy, tok) and k + 1 < len(ids):
            continue
        text = policy.decode(ids[start : k + 1]).strip()
        if text and not text.startswith("```"):
            yield ids[:prev], ids[prev : k + 1], text
            prev = k + 1
        start = k + 1
    if prev == 0 and ids:
        yield [], ids, ""


from functools import lru_cache


@lru_cache(65536)
def token_text(policy, tok):
    return policy.decode([tok])


def cycle(policy, e, comm, r, select, remaining, frontier, memory, *, scoped=False):
    window = frontier is not None
    mode = mode_at(e, r)
    following = mode_at(e, r + 1)
    channels = Counter()
    band = None
    if scoped:
        from field_budget import BANDS
        from scale_proposals import fill
        bands = BANDS[e.name]
        band = bands[(r-1) % len(bands)]
        mode = "code_o" if e.name == "crux" else band if e.name == "omega6" else e.name
    import omega_lineage
    import family
    arm = family.variant()
    if arm:
        assert scoped and e.name in ("erdos","omega6")
    topic = (mode, band) if scoped else mode
    count = plan(window, r) - plan(window, r - 1)
    assert 0 < count <= remaining and comm.world == 1
    rng = random.Random(f"set-17-{r}")
    if window:
        hist = [memory.refs(topic, rng) for _ in frontier]
    else:
        if r==1:memory.family_refs={}
        bank=memory.family_refs.get(topic,[])
        source=max(0,r-len(bands))
        assert (bool(bank)==bool(source)) and all(t["round"]==source for t in bank)
        hist,tiers=zip(*(family.references(bank,arm,r,i) for i in AG))
    recs = []
    seen = []
    samples = [[] for _ in AG]
    reasons = Counter()
    diag = Counter()

    def solve(i, ts):
        select(i)
        reqs = [Gen(policy.render(t["prompt"]), 8, e.solver_max_tokens) for t in ts]
        for t, g, answers in zip(ts, reqs, policy.generate(reqs), strict=True):
            assert len(answers) == 8 and t["author"] in [None, (i - 1) % 3]

            ballot=Counter()
            def grade(s):
                if e.name == "crux":
                    return int(core.correct(e, t, s, diag))
                try:
                    grade_result=e.grade(t["task"], s)
                    if grade_result.answer_key is not None:ballot[grade_result.answer_key]+=1
                    return int(grade_result.correct)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    return 0

            vals = [grade(text) for _, text, _ in answers]
            h = sum(vals)
            p = h / 8
            sd = math.sqrt(8 * p * (1 - p) / 7)
            exp = Counter()
            for (ids, text, trunc), v in zip(answers, vals, strict=True):
                assert ids
                x = last_tag(text) or (text.strip().splitlines() or [""])[-1]
                exp[(x[:64].replace("<", "[").replace(">", "]"), v)] += 1
                samples[i].append(
                    TrainSample(
                        policy.encode(g.prompt),
                        ids,
                        (v - p) / (sd + 1e-4),
                        0.5 / (8 * count / 3),
                        None,
                        "answer",
                    )
                )
            t.update(
                consensus=max(ballot.values(),default=0),parse_count=sum(ballot.values()),
                mode_correct=(int(t["task"].gold) in ballot and ballot[int(t["task"].gold)]==max(ballot.values())),
                hits=h,
                q=quality(h),
                solver=i,
                experience=[[x, bool(v), n] for (x, v), n in exp.most_common()],
                truncated=sum(a[2] for a in answers),
            )
            seen.append(t)

    def produce(agent, depth, sources):
        select(agent)
        batches = []
        for j, prior in enumerate(sources):
            refs = hist[j if window else agent]
            anchors = [
                dict(obj=x["obj"], sig=signature(e.name, x["obj"])) for x in refs
            ] + prior
            # Penalize literal copies of visible syntax examples too.
            examples = (
                CR
                if e.name == "crux"
                else [[mode, MATH[mode]]]
                if e.name == "omega6"
                else [SEED[e.name]]
            )
            if scoped:
                examples = []
            anchors += [dict(obj=o, sig=signature(e.name, o)) for o in examples]
            b = dict(
                i=agent,
                depth=depth,
                j=j,
                prior=prior,
                refs=refs,
                anchors=anchors,
                items=[],
                errors=[],
            )
            batches.append(b)
            recs.append(b)
        if scoped:
            fill(policy, e, mode, band, agent, batches, reasons, channels)
        for attempt in range(0 if scoped else 12):
            short_trip = e.name == "trip" and attempt >= (3 if window else 1)
            coded = short_trip and not window and attempt >= 3
            choice = Choice(tuple("234567"), 6) if coded else None
            allowed = policy.allowed(choice) if coded else None
            # On repeated malformed sets, request one missing line per draw.
            # The fixed family is context only. All problem data remains sampled.
            prefill = (
                {
                    "omega6": '["' + mode + '",',
                    "knights": '[["',
                    "fill": '["',
                    "trip": "Trip" if short_trip else '["',
                    "erdos": '{"n":',
                    "crux": '{"input":',
                }[e.name]
                if attempt >= 2 or short_trip
                else ""
            )
            if coded:
                prefill = "Trip code: "
            jobs = []
            gens = []
            for b in batches:
                need = WIDTH - len(b["items"])
                if not need:
                    continue
                if prefill:
                    need = 1
                prior = b["prior"]
                refs = b["refs"]
                raw = prompt(
                    e,
                    mode,
                    refs,
                    prior,
                    need,
                    rng,
                    3 if short_trip else attempt,
                    [x["obj"] for x in b["items"]],
                    coded=coded,
                )
                s = policy.render([dict(role="user", content=raw)])
                if len(policy.encode(s)) > 3100:
                    s = policy.render(
                        [
                            dict(
                                role="user",
                                content=prompt(
                                    e, mode, refs, prior, need, rng, 3 if short_trip else attempt, [], coded=coded
                                ),
                            )
                        ]
                    )
                s += prefill
                maxlen = min(4096 - len(policy.encode(s)), 192 * need + 32)
                if maxlen < 64 * need:
                    raise ValueError("set context too long")
                # Extra completions only fill rejected slots, never select by solver performance.
                jobs.append(b)
                gens.append(
                    Gen(s, 1 if not attempt else (4 if attempt < 3 else 8), maxlen, choice=choice)
                )
            if not jobs:
                break
            for b, g, draws in zip(jobs, gens, policy.generate(gens), strict=True):
                pid = policy.encode(g.prompt)
                for ids, _, trunc in draws:
                    if len(b["items"]) == WIDTH:
                        break
                    if not ids:
                        raise RuntimeError("empty proposal")
                    lines = (
                        [([], ids, policy.decode(ids).strip())]
                        if prefill
                        else split_ids(policy, ids)
                    )
                    for prefix, line, text in lines:
                        if len(b["items"]) == WIDTH:
                            break
                        seq = (pid + prefix, line, allowed)
                        try:
                            o = (
                                parse_trip_code(text) if coded else
                                parse_trip_line(text)
                                if short_trip
                                else json.loads(prefill + text)
                            )
                            if e.name == "omega6" and not (
                                isinstance(o, list) and len(o) == 2 and o[0] == mode
                            ):
                                o = [mode, o]
                            t = build(
                                e,
                                o,
                                mode,
                                seed=17,
                                induct=window
                                and depth == 2
                                and following == "code_f"
                                and remaining > count,
                            )
                            if (
                                len(policy.encode(policy.render(t["prompt"])))
                                + e.solver_max_tokens
                                > 4096
                            ):
                                raise ValueError("solver context")
                        except (
                            ValueError,
                            TypeError,
                            KeyError,
                            IndexError,
                            OverflowError,
                            RecursionError,
                            SyntaxError,
                            AttributeError,
                            AssertionError,
                            ZeroDivisionError,
                            UnicodeError,
                        ) as exc:
                            why = (
                                type(exc).__name__
                                if type(exc) != ValueError
                                else str(exc)[:40]
                            )
                            if isinstance(exc, json.JSONDecodeError):
                                why += ":" + exc.msg[:28]
                            elif (
                                e.name == "trip"
                                and type(exc).__name__ == "InvalidProposal"
                            ):
                                why += ":" + str(exc)[:32]
                            reasons[why] += 1
                            b["errors"].append(seq)
                            continue
                        sim = [sims(e.name, t, x) for x in b["anchors"]]
                        dup = any(
                            sims(e.name, t, x)[2] or t["key"] == x["key"]
                            for x in b["items"]
                        )
                        t.update(
                            author=agent,
                            seq=seq,
                            copy=dup or any(z[2] for z in sim),
                            valid=True,
                            reference_similarity=max((z[1] for z in sim), default=0.0),
                            attempt=attempt,
                            neighbors=[],
                            dup=dup,
                        )
                        b["items"].append(t)
        for b in batches:
            if len(b["items"]) != WIDTH:
                raise RuntimeError(
                    f"proposal exhaustion {mode} {agent} {depth} {reasons}"
                )
            for j, t in enumerate(b["items"]):
                t["neighbors"] = [
                    (k, sims(e.name, t, v)[0])
                    for k, v in enumerate(b["items"])
                    if k != j
                ]
        return [b["items"] for b in batches]

    first = {}
    second = {}
    roots = {}

    def flat(groups):
        return [x for g in groups for x in g]

    for i in AG:
        roots[i] = (
            [
                dict(build(e, o, o[0] if e.name == "omega6" else mode), author=None)
                for o in frontier
            ]
            if window
            else []
        )
        if window:
            solve(i, roots[i])
        first[i] = produce(i, 1, [[x] for x in roots[i]] if window else [[]])
    for i in AG:
        source = first[(i - 1) % 3]
        solve(i, flat(source))
        second[i] = produce(i, 2, source if window else [[x] for x in source[0]])
    for i in AG:
        solve(i, flat(second[(i - 1) % 3]))
    assert count == len(seen)
    for b in recs:
        credit("A3", b["items"])

    def utility(batch):
        return mean([x["q" if arm == "v3" else "reward"] for x in batch])

    future = []
    records = []
    for b in recs:
        i = b["i"]
        j = b["j"]
        nxt = (i + 1) % 3
        if b["depth"] == 1:
            controls = first[nxt][j]
            for k, t in enumerate(b["items"]):
                treated = second[nxt][j if window else k]
                assert all(
                    v["solver"] == (i + 2) % 3 and v["author"] == nxt
                    for v in controls + treated
                )
                t["future"] = utility(treated) - utility(controls)
                future.append(t["future"])
        # Each accepted item receives token credit. Rejected attempts remain negative.
        rows = b["items"]
        reject = b["errors"]
        rewards = [x["reward"] for x in rows] + [-1.0] * len(reject)
        mu = mean(rewards)
        sd = math.sqrt(sum((z - mu) ** 2 for z in rewards) / (len(rewards) - 1))
        w = 0.25 / (len(rewards) * len((first if b["depth"] == 1 else second)[i]))
        for k, (p, ids, token_set) in enumerate([x["seq"] for x in rows] + reject):
            adv = (rewards[k] - mu) / (sd + 1e-4) if sd > 1e-9 else 0.0
            if k < 4:
                adv += rows[k].get("future", 0.0)
                rows[k]["adv"] = adv
            samples[i].append(TrainSample(p, ids, adv, w, token_set, "problem"))
        records.append(
            dict(
                author=i,
                depth=b["depth"],
                slot=j,
                prior=[x["key"] for x in b["prior"]],
                refs=b["refs"],
                invalid=sum(b["rejected"].values()) if scoped else len(reject),
                trained_rejects=len(reject),
                future=[x.get("future", 0.) for x in rows],
                items=[
                    {
                        k: x[k]
                        for k in (
                            "obj",
                            "key",
                            "hits","consensus","parse_count","mode_correct",
                            "q",
                            "solver",
                            "copy",
                            "dup",
                            "reference_similarity",
                            "overlap",
                            "reward",
                            "adv",
                            "attempt",
                            "truncated",
                        )
                    }
                    for x in rows
                ],
            )
        )
    pool = flat([g for i in AG for g in second[i]])
    new = [t for t in seen if t["author"] is not None]
    for t in new:
        ss = t["sig"]
        memory.add(topic, (ss[0], ss[1]), (topic, ss[2]), t["obj"], t["hits"], r)
    assert all(abs(sum(s.weight for s in g) - 1) < 1e-6 for g in samples)
    coverage = {}
    if scoped and e.name == "omega6":
        import omega_coverage
        coverage = omega_coverage.summarize(band, new)
        assert all(coverage.get(k,0) >= len(recs) for k in omega_coverage.SLOTS[band])
    fail = sum(reasons.values())
    lineage = None
    if window:
        next_roots, lineage = family.advance(memory,r,band,frontier,pool,remaining-count)
    else:
        next_roots = None
        memory.family_refs[topic]=family.reference_pool(pool,r)
        lineage=dict(family=family.family(band),arm=arm,source_round=max(0,r-len(bands)),tiers=list(tiers))
    return samples, dict(
        unique=count,
        solver_samples=count * 8,
        mode=mode,
        band=band, coverage=coverage, channels=dict(channels),
        proposals=(channels["json_draws"] + channels["digits_draws"]) if scoped else len(new)+fail,
        invalid=fail,
        reasons=dict(reasons),
        induction=dict(diag),
        copies=sum(t["copy"] for t in new),
        within_duplicates=sum(t["dup"] for t in new),
        distinct=len({t["key"] for t in seen}),
        mixed=sum(0 < t["hits"] < 8 for t in seen),
        shapes=len({(t["sig"][0], t["sig"][1]) for t in new}),
        memory_size=len(memory.data),
        mean_p=mean([t["hits"] / 8 for t in seen]),
        future=future,
        roots=[
            [dict(key=x["key"], hits=x["hits"], obj=x["obj"]) for x in roots[i]]
            for i in AG
        ],
        next_frontier=next_roots,
        lineage=lineage,
        sets=records,
    )
