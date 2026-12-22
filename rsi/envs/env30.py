"""Two 30k baselines. The public split is read only by evaluation / offline checks."""

import ast, hashlib, json, re, random, string
from pathlib import Path
from functools import lru_cache
from rsi.core.types import Task, Grade
from rsi.envs.base import Env, decode_fields, field_root, register
from exedec.tasks.robust_fill import dsl as D
from exedec.tasks.robust_fill.tokens import build_token_tables

SPLITS = "NONE LENGTH_GENERALIZATION COMPOSE_DIFFERENT_CONCEPTS SWITCH_CONCEPT_ORDER COMPOSE_NEW_OP ADD_OP_FUNCTIONALITY".split()
IDS = build_token_tables()[0]


def digest(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def answer(s):
    s = s.strip()
    m = re.search(r"<answer>(.*?)</answer>\s*$", s, re.S | re.I)
    if m and len(re.findall("<answer>", s, re.I)) == 1:
        return m[1].strip()
    return s


def choices(r, xs):
    return r.sample(list(xs), 4)


class Bench(Env):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.blocked = set()
        if self.data_dir:
            self.blocked = set(
                (self.data_dir / (self.name + ".exclude")).read_text().splitlines()
            )

    def checked(self, t):
        if t.key in self.blocked:
            raise ValueError("holdout overlap")
        return t

    def solver_prompt(self, t):
        return [dict(role="user", content=t.question)]

    def fixed(self, i):
        return self.bank[i]

    def load_bank(self):
        p = self.data_dir / (self.name + ".bank")
        self.bank = []
        for row in p.read_text().splitlines():
            key, q, g = json.loads(row)
            self.bank.append(Task(q, g, key))
        assert len(self.bank) == len({t.key for t in self.bank}) == 30000

    def holdout(self, split):
        assert split == "test"
        return [
            Task(q, g, k)
            for k, q, g in map(
                json.loads,
                (self.data_dir / (self.name + ".test")).read_text().splitlines(),
            )
        ]


def trip_task(ds, edges, dates, ident=None):
    n = len(ds)
    code = string.ascii_uppercase[:n]
    edges = sorted(set(map(tuple, edges)))
    dates = sorted(map(tuple, dates))
    dur = " ".join(f"{c}={d}" for c, d in zip(code, ds))
    routes = " ".join(code[a] + ">" + code[b] for a, b in edges)
    events = "; ".join(f"{code[i]} on days {a}-{b}" for i, a, b in dates)
    q = (
        f"Visit all {n} cities exactly once in {1 + sum(ds) - n} days. Start on day 1. "
        "A flight day counts in BOTH cities: if A lasts 3 days from day 1, the next city starts on day 3. "
        "Take only listed directed flights. Respect every required stay for the full indicated date range.\n"
        f"Days in each city: {dur}\nFlights: {routes}\nRequired stays: {events or 'none'}\n"
        "Find a valid order. End with <answer> followed by all city letters in order, no repetitions, then </answer>. Example format: <answer>CAB</answer>."
    )
    gold = [list(ds), edges, dates]
    # Label-invariant refinement. Collisions conservatively exclude additional tasks.
    initial = [(ds[i], tuple((a, b) for j, a, b in dates if j == i)) for i in range(n)]
    colors = [sorted(set(initial)).index(v) for v in initial]
    history = [sorted(initial)]
    for _ in range(n):
        sig = [
            (
                colors[i],
                tuple(sorted(colors[b] for a, b in edges if a == i)),
                tuple(sorted(colors[a] for a, b in edges if b == i)),
            )
            for i in range(n)
        ]
        history.append(sorted(sig))
        new = [sorted(set(sig)).index(v) for v in sig]
        if len(set(colors)) == len(set(new)):
            break
        colors = new
    return Task(q, gold, ident or "trip:" + digest(history))


def valid_trip(t, order):
    ds, edges, dates = t.gold
    if sorted(order) != list(range(len(ds))):
        return False
    if any(
        [i, j] not in edges and (i, j) not in edges for i, j in zip(order, order[1:])
    ):
        return False
    starts = {}
    d = 1
    for i in order:
        starts[i] = d
        d += ds[i] - 1
    return all(starts[i] <= a and starts[i] + ds[i] - 1 >= b for i, a, b in dates)


@register("trip")
class Trip(Bench):
    def root(self, rng):
        n = rng.choice([3, 4, 4, 5, 5, 6, 7, 8])
        codes = string.ascii_uppercase[:n]
        paths = []
        while len(paths) < 4:
            p = "".join(rng.sample(codes, n))
            if p not in paths:
                paths.append(p)
        fields = [("secret route", paths)]
        fields += [(c + " stay days", choices(rng, range(2, 8))) for c in codes]
        # Proposer decides the ordering, durations, anchor positions and distractor graph.
        fields.append(
            (
                "reveal dates for",
                choices(
                    rng,
                    [codes[i] for i in range(n)]
                    + [codes[i] + codes[j] for i in range(n) for j in range(i + 1, n)],
                ),
            )
        )
        graphs = []
        for p in (0.15, 0.30, 0.45, 0.60):
            graphs.append(
                " ".join(
                    a + ">" + b
                    for a in codes
                    for b in codes
                    if a != b and rng.random() < p
                )
                or codes[0] + ">" + codes[1]
            )
        rng.shuffle(graphs)
        fields.append(("extra flights", graphs))
        return field_root(
            "Design a solvable itinerary puzzle. Dates follow the secret route; its direct flights are included. Choose instructive detours.",
            fields,
            rng.randrange(2**32),
        )

    def compile(self, root, text):
        path, *rest = decode_fields(root, text)
        ds, anchor, extra = rest[:-2], rest[-2], rest[-1]
        order = [ord(x) - 65 for x in path]
        edges = list(zip(order, order[1:])) + [
            (ord(e[0]) - 65, ord(e[2]) - 65) for e in extra.split()
        ]
        dates = []
        d = 1
        for i in order:
            if chr(i + 65) in anchor:
                dates.append((i, d, d + ds[i] - 1))
            d += ds[i] - 1
        t = trip_task(ds, edges, dates)
        assert valid_trip(t, order)
        return self.checked(t)

    def grade(self, t, response):
        s = answer(response).upper()
        if not re.fullmatch(r"[A-J](?:(?:\s*(?:->|→|,|-)?\s*)[A-J]){2,9}", s):
            return Grade(0.0, False)
        seq = re.findall("[A-J]", s)
        ok = valid_trip(t, [ord(x) - 65 for x in seq])
        return Grade(float(ok), ok, "".join(seq))

    def official(self, root):
        raw = json.loads((root / "trip_planning.json").read_text())
        for name, ex in raw.items():
            body, flight = ex["prompt_0shot"].split(
                "Here are the cities that have direct flights:\n"
            )
            labels = sorted(ex["cities"].split("**"))
            durations = dict(
                zip(ex["cities"].split("**"), map(int, ex["durations"].split("**")))
            )
            order = [labels.index(c) for c in ex["cities"].split("**")]
            ds = [durations[c] for c in labels]
            edges = []
            dates = []
            for term in flight.split(".\n")[0].strip(". \n").split(", "):
                if term.startswith("from "):
                    a, b = term[5:].split(" to ")
                else:
                    a, b = term.split(" and ")
                    edges.append((labels.index(b), labels.index(a)))
                edges.append((labels.index(a), labels.index(b)))
            for sent in body.split(". "):
                if "day " not in sent:
                    continue
                (i,) = [j for j, c in enumerate(labels) if c in sent]
                a, b = map(int, re.findall(r"day (\d+)", sent))
                dates.append((i, a, b))
            t = trip_task(ds, edges, dates)
            assert valid_trip(t, order)
            t.meta["source"] = name
            t.meta["ref"] = "".join(chr(i + 65) for i in order)
            yield t


SIG = {
    "GetAll": "t",
    "GetFirst": "ti",
    "GetToken": "ti",
    "ToCase": "c",
    "Trim": "",
    "Replace": "dd",
    "GetSpan": "ribrib",
    "GetUpto": "r",
    "GetFrom": "r",
    "ConstStr": "s",
    "SubStr": "pp",
    "Remove": "ti",
    "RemoveAll": "t",
    "Substitute": "tis",
    "SubstituteAll": "ts",
    "Compose": "ee",
}
NAMES = {s.lower(): s for s in SIG}


def arg(node, kind, depth=0):
    if kind == "e":
        if (
            depth > 1
            or not isinstance(node, ast.Call)
            or node.keywords
            or not isinstance(node.func, ast.Name)
        ):
            raise ValueError()
        fn = NAMES[node.func.id.lower()]
        args = [arg(v, k, depth + 1) for v, k in zip(node.args, SIG[fn], strict=True)]
        if fn == "Compose" and (
            not isinstance(args[0], D.Modification)
            or not isinstance(args[1], (D.Modification, D.Substring))
        ):
            raise ValueError()
        return getattr(D, fn)(*args)
    if kind in "ip":
        v = ast.literal_eval(node)
        if type(v) != int or v not in (D.INDEX if kind == "i" else range(-100, 101)):
            raise ValueError()
        return v
    if kind in "sd" or (kind == "r" and isinstance(node, ast.Constant)):
        v = ast.literal_eval(node)
        if (
            type(v) != str
            or len(v) != 1
            or v not in (D.CHARACTER if kind == "s" else D.DELIMITER)
        ):
            raise ValueError()
        return v
    if not isinstance(node, ast.Name):
        raise ValueError()
    return {"t": D.Type, "r": D.Type, "c": D.Case, "b": D.Boundary}[kind][
        node.id.upper()
    ]


@lru_cache(4096)
def compile_program(s):
    if len(s) > 900 or "#" in re.sub(r"""(['"])#\1""", "", s):
        raise ValueError()
    root = ast.parse(s, mode="eval").body
    if (
        isinstance(root, ast.Call)
        and isinstance(root.func, ast.Name)
        and root.func.id.lower() == "concat"
        and not root.keywords
    ):
        nodes = root.args
    else:
        nodes = [root]
    if not 1 <= len(nodes) <= 12:
        raise ValueError()
    return D.Concat(*(arg(n, "e") for n in nodes))


def express(v):
    if isinstance(v, D.Concat):
        args = v.expressions
    elif isinstance(v, D.Expression):
        args = list(vars(v).values())
    elif isinstance(v, (D.Type, D.Boundary, D.Case)):
        return v.name
    else:
        return repr(v)
    return type(v).__name__ + "(" + ",".join(map(express, args)) + ")"


HELP = """Infer a single RobustFill program mapping each input to its output. Use only this DSL. Every expression reads the original input. Concat(e,...) joins outputs. Compose(modifier,e) applies the modifier to e's output.
GetToken(T,i) takes the i-th match (1-based, -1 last); GetAll(T) joins all matches; GetFirst(T,i) joins first i. T: WORD letters, NUMBER digit runs, DIGIT one digit, ALPHANUM, ALL_CAPS, PROP_CASE, LOWER, CHAR. SubStr(a,b) inclusive positions. ConstStr('c') one character. ToCase(ALL_CAPS/LOWER/PROPER), Trim(), Replace('d','d'), Remove(T,i), RemoveAll(T), Substitute(T,i,'c'), SubstituteAll(T,'c'). GetUpto(R), GetFrom(R), GetSpan(R,i,B,R,i,B) with R a type or quoted delimiter, B START or END.
Examples: extract numbers from "Ab12 c3" -> "123": <answer>GetAll(NUMBER)</answer>. Last word then first number: <answer>Concat(GetToken(WORD,-1),GetToken(NUMBER,1))</answer>. Return only the program inside <answer>...</answer>. No Python or variable x.
"""


def fill_task(xs, ys):
    body = "\n".join(
        json.dumps(x) + " -> " + json.dumps(y) for x, y in zip(xs, ys, strict=True)
    )
    return Task(HELP + body, [xs, ys], "fill:" + digest(sorted(zip(xs, ys))))


def example(r):
    pieces = []
    for _ in range(r.randint(2, 4)):
        chars = "".join(r.choices(string.ascii_lowercase, k=r.randint(2, 5)))
        w = r.choice([chars, chars.title(), chars.upper()])
        n = str(r.randint(10, 999))
        pieces.extend(r.choice([(w, n), (n, w)]))
    return "".join(
        (r.choice([" ", ".", ",", "/", ":", ""]) if i else "") + x
        for i, x in enumerate(pieces)
    )


OPS = [
    "GetAll(NUMBER)",
    "GetAll(WORD)",
    "GetToken(WORD,1)",
    "GetToken(WORD,-1)",
    "GetToken(NUMBER,1)",
    "GetToken(NUMBER,-1)",
    "ToCase(ALL_CAPS)",
    "ToCase(LOWER)",
    "GetFirst(WORD,2)",
    "GetFirst(NUMBER,2)",
    "SubStr(1,3)",
    "SubStr(-3,-1)",
    "RemoveAll(NUMBER)",
    "RemoveAll(WORD)",
    "Remove(WORD,1)",
    "Remove(NUMBER,-1)",
    "SubstituteAll(NUMBER,'#')",
    "Compose(ToCase(ALL_CAPS),GetToken(WORD,1))",
    "Compose(ToCase(LOWER),GetAll(WORD))",
]


@register("fill")
class Fill(Bench):
    def root(self, rng):
        slots = rng.choice([1, 1, 2, 2, 3])
        fields = [("expression " + str(i + 1), choices(rng, OPS)) for i in range(slots)]
        for i in range(4):
            fields.append(("input " + str(i + 1), [example(rng) for _ in range(4)]))
        return field_root(
            "Create a RobustFill challenge. Concatenate selected expressions in order. Choose four informative inputs to distinguish competing string rules.",
            fields,
            rng.randrange(2**32),
        )

    def compile(self, root, text):
        fields = decode_fields(root, text)
        xs = fields[-4:]
        program = compile_program("Concat(" + ",".join(fields[:-4]) + ")")
        if len(set(xs)) != 4:
            raise ValueError("duplicate example")
        ys = list(map(program, xs))
        if len(set(ys)) < 2:
            raise ValueError("constant task")
        t = fill_task(xs, ys)
        rng = random.Random("hidden/" + t.key)
        hidden = [example(rng) for _ in range(4)]
        t.gold = [xs + hidden, ys + list(map(program, hidden))]
        return self.checked(t)

    def grade(self, t, response):
        s = answer(response)
        try:
            p = compile_program(s)
            xs, ys = t.gold
            ok = all(p(x) == y for x, y in zip(xs, ys, strict=True))
            return Grade(float(ok), ok, s)
        except (
            SyntaxError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OverflowError,
            RecursionError,
            AssertionError,
        ):
            return Grade(0.0, False)

    def official(self, root):
        for split in SPLITS:
            for idx, line in enumerate(
                (root / (split + ".jsonl")).read_text().splitlines()
            ):
                obj = json.loads(line)["test_problem"]
                xs, ys = obj["inputs"], obj["outputs"]
                assert len(xs) == len(ys) == 4
                prog = D.decode_program(
                    list(map(int, obj["program"].replace("|", " ").split())) + [2], IDS
                )
                t = fill_task(xs, ys)
                assert list(map(prog, xs)) == ys
                t.meta.update(source=f"{split}:{idx}", ref=express(prog))
                yield t
