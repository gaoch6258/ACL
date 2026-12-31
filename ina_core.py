import ina_tasks as tasks

"""One version-locked A->B->C, B->C->A, C->A->B round. No gradient crosses an agent boundary."""

import ast, hashlib, json, random, math
from collections import Counter
from rsi.envs.ina_crux import GRAMMAR
from rsi.envs.crux import typed_literal, extract_literal
from rsi.envs.base import payload, last_tag
from rsi.core.types import Root
from rsi.policy.policy import Gen
from rsi.policy.learner import TrainSample

MODES = ("code_o", "code_i", "code_f")
DESC = {
    "code_o": "predict the exact output",
    "code_i": "recover a possible input from the program and output",
    "code_f": "infer the operations from input-output pairs",
}


def compact(x):
    return json.dumps(x, ensure_ascii=True, separators=(",", ":"))


def sign(x):
    return hashlib.sha256(x.encode()).hexdigest()[:16]


def mean(v):
    return sum(v) / len(v)


def kind(x):
    if isinstance(x, list):
        return "L" if type(x[0]) is int else "W"
    return "S" if isinstance(x, str) else "D"


def render(policy, s):
    return policy.render([dict(role="user", content=s)])


def run(env, obj):
    return env.build(Root(""), obj)


def trials(env, obj, first):
    """Only fixed, typed DSL templates can run. No generated Python is accepted."""
    r = random.Random("ina-v1/" + first.key)
    x = obj["input"]
    pairs = [(x, first.gold)]

    def word():
        return "".join(r.choices("abcdZQ1", k=r.randint(2, 5)))

    for _ in range(40):
        if len(pairs) == 8:
            break
        n = r.randint(3, 7)
        v = {
            "L": lambda: [r.randint(-6, 15) for _ in range(n)],
            "S": lambda: " ".join(word() for _ in range(r.randint(1, 3))),
            "W": lambda: [word() for _ in range(n)],
            "D": lambda: {word(): r.randint(0, 9) for _ in range(n)},
        }[kind(x)]()
        if any(v == a for a, _ in pairs):
            continue
        try:
            y = run(env, dict(obj, input=v)).gold
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        pairs.append((v, y))
    if len(pairs) != 8 or len(set(y for _, y in pairs[:4])) < 2:
        raise ValueError("constant or insufficient examples")
    return pairs


def make(env, text, mode):
    obj = payload(text)
    t = env.compile(Root(""), text)
    # Retain only fields actually used in the compiled program.
    code = t.key.rsplit("\nf(", 1)[0]
    obj = {
        k: obj[k]
        for k in ("input", "ops", "s", "k")
        if k in ("input", "ops") or (", " + k + "):" in code.splitlines()[0])
    }
    extra = {k: v for k, v in obj.items() if k in ("s", "k")}
    pairs = None
    if mode == "code_o":
        prompt = env.solver_prompt(t)[0]["content"]
    elif mode == "code_i":
        prompt = (
            f"{code}\nFixed extra parameters: {compact(extra)}. Find any first argument that produces the Python result {t.gold}. "
            "Use a nonempty input of the indicated type "
            + kind(obj["input"])
            + " (L=list of 1-12 integers -50..50, S=printable ASCII string up to 32, W=list of 1-12 short words, D=word to integer dictionary up to 10 entries). "
            "Reply with only the Python literal inside <answer>...</answer>."
        )
    else:
        pairs = trials(env, obj, t)
        prompt = (
            "Infer a typed pipeline producing all these examples. It must generalize to four unseen inputs. "
            "L=int list, S=string, W=word list, I=int, D=word to int dictionary. "
            "Names with (k) or (s) require the corresponding fixed parameter. Use names only. stride takes every other element.\n"
            + GRAMMAR
            + "\nFixed parameters "
            + compact(extra)
            + "\n"
            + "\n".join(repr(x) + " -> " + y for x, y in pairs[:4])
            + "\nChoose the shortest solution you can find. Try a single operation first. "
            'For example, to reverse an integer list use <answer>["reverse"]</answer>. '
            'To sort and then take every other element use <answer>["sort","stride"]</answer>. '
            "Use double quotes. No arguments or parentheses. "
            "Return only a JSON array of 1-6 operation names inside <answer>...</answer>."
        )
    return dict(
        obj=obj, task=t, mode=mode, prompt=prompt, pairs=pairs, key=sign(prompt)
    )


def correct(env, p, text, diagnostics=None):
    try:
        if p["mode"] in ("code_o", "omega6", "knights"):
            return bool(env.grade(p["task"], text).correct)
        obj = p["obj"]
        if p["mode"] == "code_i":
            v = extract_literal(text)
            if kind(v) != kind(obj["input"]):
                return False
            ans = run(env, dict(obj, input=v)).gold
            return typed_literal(ast.literal_eval(ans)) == typed_literal(
                ast.literal_eval(p["task"].gold)
            )
        ops = payload(last_tag(text) or text)
        if (
            type(ops) != list
            or not 1 <= len(ops) <= 6
            or not all(type(x) == str for x in ops)
        ):
            return False
        if diagnostics is not None:
            diagnostics["parsed"] += 1
        for pair_index, (x, y) in enumerate(p["pairs"]):
            ans = run(env, dict(obj, input=x, ops=ops)).gold
            if diagnostics is not None and pair_index == 0:
                diagnostics["executable"] += 1
            if typed_literal(ast.literal_eval(ans)) != typed_literal(
                ast.literal_eval(y)
            ):
                return False
            if diagnostics is not None and pair_index == 3:
                diagnostics["visible"] += 1
        if diagnostics is not None:
            diagnostics["all"] += 1
        return True
    except (
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        RecursionError,
        SyntaxError,
        OverflowError,
    ):
        return False


def instruction(env, mode, parent=None, retry=False):
    prefix = env.root(random.Random(17)).instruction
    if retry:
        prefix = (
            "Create one varied exercise using a list of integers. Use one or two operations. "
            "List to list: reverse, sort, unique, even, stride, rotate, prefix, diff, addindex. "
            "List to number: sum, len, max, nunique. Only use these last. "
            "Use exact lowercase names. Do not include the computed answer."
        )
    if parent is not None:
        prefix += "\nYou attempted this problem (JSON specification): " + compact(
            parent["obj"]
        )
        prefix += "\nYour 8 final answers, counts and verification results: " + compact(
            parent["experience"]
        )
        prefix += "\nImprove or reinterpret this problem based on that experience for the next student."
    return (
        prefix
        + "\nDesign one task where a student must "
        + DESC[mode]
        + ". Output one compact JSON object with input and ops. Use 1-6 valid operations. End after the object."
    )


def quality(h):
    return h * (8 - h) / 16.0


def credit(parents, children):
    """Each slot holds (author, parent id). Only the next solver scores the author's original questions."""
    base = [mean([parents[i, j]["q"] for j in range(4)]) for i in range(3)]
    out = {}
    for (i, j), p in parents.items():
        b = (i + 1) % 3
        assert p["solver"] == b
        vals = [children[i, j, k] for k in range(4)]
        assert all(t["solver"] == (b + 1) % 3 and t["author"] == b for t in vals)
        out[i, j] = mean([t["q"] for t in vals]) - base[b]
    return base, out


def cycle(policy, env, comm, round_no, select, remaining=30000):
    if remaining < 60 or remaining % 60:
        raise ValueError("requires complete 60-group rounds")
    modes = tasks.modes(env)
    mode = modes[(round_no - 1) % len(modes)]
    assert comm.world in (1, 2)
    r = comm.rank
    samples = [[] for _ in range(3)]
    actions = [[] for _ in range(3)]
    errors = Counter()

    diagnostics = Counter()
    produce, solve = sampler(
        policy, env, comm, round_no, select, mode, samples, actions, errors, diagnostics
    )
    # Both ranks keep a stable subset of parent IDs all the way through grandchildren.
    local = list(range(r, 4, comm.world))
    parents = {}
    for i in range(3):
        parents.update(produce(i, {(i,): (None, [(i, j) for j in local])}))
    children = {}
    for i in range(3):
        b = (i + 1) % 3
        solve(b, {(i, j): parents[i, j] for j in local})
        groups = {(i, j): (parents[i, j], [(i, j, k) for k in range(4)]) for j in local}
        children.update(produce(b, groups))
    for i in range(3):
        solve((i + 2) % 3, {k: t for k, t in children.items() if k[0] == i})

    def small(t):
        return {k: t[k] for k in ("q", "solver", "hits", "author", "key", "obj")}

    parts = comm.all_gather(
        (
            {k: small(t) for k, t in parents.items()},
            {k: small(t) for k, t in children.items()},
            [[key for key, slot, _, _ in group if slot is None] for group in actions],
            dict(errors),
            dict(diagnostics),
        )
    )
    ps = {k: t for part in parts for k, t in part[0].items()}
    cs = {k: t for part in parts for k, t in part[1].items()}
    assert len(ps) == 12 and len(cs) == 48
    base, future = credit(ps, cs)
    fail = Counter(key for part in parts for group in part[2] for key in group)
    # No second centering of delayed credit. The control is a detached scalar, never a penalty on B.
    means = {(i,): (0.1 + base[i]) * 4 / (4 + fail[i,]) for i in range(3)}
    for i, j in ps:
        means[i, j] = sum(0.1 + cs[i, j, k]["q"] for k in range(4)) / (4 + fail[i, j])
    for i, group in enumerate(actions):
        for key, slot, prompt, ids in group:
            is_parent = len(key) == 1
            now = (
                (0.1 + (ps if is_parent else cs)[slot]["q"])
                if slot is not None
                else 0.0
            )
            adv = (
                now
                - means[key]
                + (future[slot] if is_parent and slot is not None else 0.0)
            )
            weight = (0.25 if is_parent else 0.25 / 4) / (4 + fail[key])
            samples[i].append(
                TrainSample(
                    policy.encode(prompt),
                    ids,
                    adv,
                    weight,
                    policy.allowed(tasks.proposal_root(env, mode, round_no).choice)
                    if mode == "polygon"
                    else None,
                    "problem",
                )
            )
    bad = sum(fail.values())
    allq = [*ps.values(), *cs.values()]
    summary = dict(
        induction=dict(sum((Counter(z[4]) for z in parts), Counter())),
        mode=mode,
        unique=60,
        solver_samples=480,
        proposals=60 + bad,
        invalid=bad,
        distinct=len({t["key"] for t in allq}),
        mixed=sum(0 < t["hits"] < 8 for t in allq),
        mean_p=mean([t["hits"] / 8 for t in allq]),
        base=base,
        future=[mean([future[i, j] for j in range(4)]) for i in range(3)],
        branches=[
            dict(
                parent_id=[i, j],
                parent=ps[i, j],
                children=[cs[i, j, k] for k in range(4)],
                future=future[i, j],
            )
            for i, j in sorted(ps)
        ],
        reasons=dict(sum((Counter(z[3]) for z in parts), Counter())),
    )
    return samples, summary


def sampler(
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
    answers_per_agent=160,
    window=False,
):
    r = comm.rank
    new = env.name != "crux"
    root = tasks.proposal_root(env, mode, round_no) if new else None
    choice = root.choice if root else None

    def generate(reqs):
        if not reqs:
            return []
        if any(len(policy.encode(g.prompt)) + g.max_tokens > 4096 for g in reqs):
            raise ValueError("context")
        return policy.generate(reqs)

    def produce(a, groups, require_induction=False):
        # Uniqueness within a sibling group. Invalid attempts receive zero format and utility, and train too.
        select(a)
        chosen = {}
        done = {key: set() for key in groups}
        for attempt in range(24):
            todo = []
            reqs = []
            for key, (p, slots) in groups.items():
                missing = [s for s in slots if s not in chosen]
                if not missing:
                    continue
                if new:
                    prompt = render(
                        policy,
                        tasks.propose(env, root, mode, p, round_no, a, key, attempt),
                    )
                else:
                    hint = (
                        " Invent a NEW input. Never copy the previous input or the examples. Change multiple values, not just the operations."
                        " Each operation receives the output of the previous one. A list of integers starts at L. "
                        "After a number-producing step like sum, stop or use only I operations. "
                        "Use exact lower-case operation names without arguments, symbols or type labels. "
                        'Examples of legal JSON: {"input":[6,2,7,4],"ops":["reverse"]} or '
                        '{"input":[5,1,8,2],"ops":["sort","stride","sum"]}. '
                        "Vary the length, order and contents. Return ONLY one JSON object."
                    )
                    if mode == "code_f":
                        hint += " Prefer one easy-to-identify operation at first. Avoid constant outputs."
                    if attempt:
                        rng = random.Random(
                            f"ina-format/{round_no}/{r}/{a}/{key}/{attempt}"
                        )
                        hint += f" For variety, try including {rng.randint(-49, 49)} and {rng.randint(-49, 49)} in a new list of {rng.randint(4, 9)} integers. Choose the other values yourself."
                    if attempt >= 2:
                        hint += ' Reply in precisely this format with fresh numbers and your chosen operation: {"input":[4,8,1,3],"ops":["sort"]}'
                    prompt = render(
                        policy, instruction(env, mode, p, retry=attempt >= 2) + hint
                    )
                todo.append((key, missing, prompt))
                reqs.append(
                    Gen(
                        prompt,
                        (
                            max(4, len(missing))
                            if new and attempt
                            else len(missing)
                            if window or not attempt
                            else max(len(missing), 3)
                        ),
                        choice.length if choice else 192,
                        choice,
                        0.8,
                    )
                )
            if not reqs:
                break
            for (key, missing, prompt), batch in zip(todo, generate(reqs), strict=True):
                for ids, text, trunc in batch:
                    if not missing:
                        break
                    if not ids:
                        raise RuntimeError("empty proposal tokens")
                    try:
                        t = (
                            tasks.parse(env, text, mode, round_no)
                            if new
                            else make(env, text, mode)
                        )
                        if require_induction:
                            trials(env, t["obj"], t["task"])
                        if t["key"] in done[key]:
                            raise ValueError("duplicate")
                    except (
                        TypeError,
                        ValueError,
                        IndexError,
                        KeyError,
                        RecursionError,
                        OverflowError,
                    ) as exc:
                        reason = (
                            str(exc)
                            if isinstance(exc, ValueError)
                            else type(exc).__name__
                        )
                        errors[reason[:50]] += 1
                        actions[a].append((key, None, prompt, ids))
                        continue
                    slot = missing.pop(0)
                    done[key].add(t["key"])
                    t["author"] = a
                    chosen[slot] = t
                    actions[a].append((key, slot, prompt, ids))
        if len(chosen) != sum(len(v[1]) for v in groups.values()):
            raise RuntimeError(f"proposal exhaustion {mode} {a} {errors}")
        return chosen

    def solve(a, problems):
        select(a)
        items = list(problems.items())
        reqs = [
            Gen(
                policy.render(t["prompt"]) if new else render(policy, t["prompt"]),
                8,
                env.solver_max_tokens,
                None,
                0.8,
            )
            for _, t in items
        ]
        for (slot, t), gen, batch in zip(items, reqs, generate(reqs), strict=True):
            assert len(batch) == 8 and (
                t["author"] == (a - 1) % 3 or (window and t["author"] is None)
            )
            rewards = [int(correct(env, t, text, diagnostics)) for _, text, _ in batch]
            avg = mean(rewards)
            sd = math.sqrt(sum((v - avg) ** 2 for v in rewards) / 7)
            exp = Counter()
            for (ids, text, _), v in zip(batch, rewards):
                if not ids:
                    raise RuntimeError("empty answer tokens")
                ans = (
                    last_tag(text) or text.strip().splitlines()[-1]
                    if text.strip()
                    else ""
                )[:120]
                if env.name == "omega6":
                    value = tasks.last_boxed_int(text)
                    if value is not None:
                        ans = str(value)
                ans = ans.replace("<", "[").replace(">", "]")
                exp[(ans, v)] += 1
                samples[a].append(
                    TrainSample(
                        policy.encode(gen.prompt),
                        ids,
                        (v - avg) / (sd + 1e-4),
                        0.5 / answers_per_agent,
                        None,
                        "answer",
                    )
                )
            t.update(
                hits=sum(rewards),
                solver=a,
                q=quality(sum(rewards)),
                experience=[
                    [s, "correct" if v else "wrong", count]
                    for (s, v), count in exp.items()
                ],
            )

    return produce, solve
