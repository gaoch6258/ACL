"""Six training-only task builders and structural signatures."""

import ast, json, random, re
from collections import Counter
from functools import lru_cache
import networkx as nx
import ina_core as core
from ina_core import compact, sign
from rsi.core.types import Root
from rsi.envs.base import payload
from rsi.envs.ina_crux import FreeCrux, check
from rsi.envs.ina_knights import FreeKnights
from rsi.envs.set_tasks import FreeGraph, FreeMath

SIZES = {
    k: {"test": n}
    for k, n in [
        ("crux", 800),
        ("knights", 500),
        ("erdos", 296),
        ("trip", 1600),
        ("fill", 1200),
    ]
}
SIZES["omega6"] = {"test_in": 600, "test_out": 300}
SEED = {
    "crux": {"input": [4, 1, 7, 2], "ops": ["reverse"]},
    "knights": [["and", 2, -3], -1, 2],
    "erdos": {
        "n": 6,
        "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]],
        "query": "diameter",
    },
    "omega6": ["gcd", [6, [2, 3, 2]]],
    "trip": ["BCA", [3, 2, 4], "C", ["AC"]],
    "fill": ["GetAll(NUMBER)", ["a2 b3", "z71", "12 th", "y6"]],
}


def create(b, data):
    if b in ("trip", "fill"):
        from rsi.envs.env30 import Trip, Fill

        e = (Trip if b == "trip" else Fill)(data_dir=data)
    else:
        e = dict(crux=FreeCrux, knights=FreeKnights, erdos=FreeGraph, omega6=FreeMath)[
            b
        ](data_dir=data)
    assert e.name == b
    e.solver_max_tokens = dict(
        trip=512, fill=192, erdos=1024, crux=512, knights=2048, omega6=2048
    )[b]
    return e


def mode_at(e, r):
    return (
        core.MODES[(r - 1) % 3]
        if e.name == "crux"
        else e.families[(r - 1) % 6]
        if e.name == "omega6"
        else e.name
    )


def parse_trip_code(text):
    """Bijective emergency spelling for 6**6 three-city specifications."""
    check(len(text) == 6 and all(c in "234567" for c in text), "trip digits")
    r, a, b, c, anchor, flight = map(int, text)
    route = ("ABC", "ACB", "BAC", "BCA", "CAB", "CBA")[r - 2]
    dates = ("A", "B", "C", "AB", "AC", "BC")[anchor - 2]
    extra = ([], ["AB"], ["AC"], ["BA"], ["BC"], ["CA"])[flight - 2]
    return [route, [a, b, c], dates, extra]


def parse_trip_line(text):
    """Short spelling of exactly the same four model-selected fields."""
    first = text.strip().splitlines()
    check(bool(first), "empty trip line")
    line = re.sub(r"^(?:itinerary|trip)\s*:?\s*", "", first[0], flags=re.I)
    line = re.sub(r"[\[\]\"'(),;|:]", " ", line.upper().strip(".` "))
    fields = line.split()
    check(len(fields) >= 3, "trip field count")
    route = fields.pop(0)
    check(3 <= len(route) <= 8, "trip route length")
    digits = ""
    while fields and fields[0].isdigit():
        digits += fields.pop(0)
    check(
        len(digits) == len(route) and all(c in "234567" for c in digits),
        "trip duration digits",
    )
    check(bool(fields), "trip missing anchor")
    return [route, list(map(int, digits)), fields[0], fields[1:]]


def trip(e, o):
    from rsi.envs.env30 import trip_task, valid_trip

    path, d, a, extra = o
    n = len(d)
    letters = "ABCDEFGH"[:n]
    check(
        isinstance(path, str) and 3 <= n <= 8 and sorted(path) == list(letters), "route"
    )
    check(
        isinstance(d, list) and all(type(x) == int and 2 <= x <= 7 for x in d), "days"
    )
    check(
        isinstance(a, str)
        and 1 <= len(a) <= 2
        and len(set(a)) == len(a)
        and set(a) <= set(letters),
        "dates",
    )
    check(
        isinstance(extra, list)
        and len(extra) <= 20
        and all(
            type(p) == str and len(p) == 2 and p[0] != p[1] and set(p) <= set(letters)
            for p in extra
        ),
        "flights",
    )
    route = list(map(letters.index, path))
    edges = list(zip(route, route[1:])) + [tuple(map(letters.index, p)) for p in extra]
    dates = []
    day = 1
    for i in route:
        if letters[i] in a:
            dates.append((i, day, day + d[i] - 1))
        day += d[i] - 1
    t = trip_task(d, edges, dates)
    check(valid_trip(t, route), "invalid trip")
    return e.checked(t)


def fill(e, o):
    from rsi.envs.env30 import compile_program, example, fill_task

    program, xs = o
    check(
        type(program) == str
        and len(program) <= 160
        and type(xs) == list
        and len(xs) == 4
        and all(
            type(x) == str and x.isascii() and x.isprintable() and 1 <= len(x) <= 48
            for x in xs
        )
        and len(set(xs)) == 4,
        "examples",
    )
    f = compile_program(program)
    ys = list(map(f, xs))
    check(len(set(ys)) >= 2 and max(map(len, ys)) <= 96, "unhelpful")
    t = fill_task(xs, ys)
    rng = random.Random("hidden/" + t.key)
    hidden = [example(rng) for _ in range(4)]
    t.gold = [xs + hidden, ys + list(map(f, hidden))]
    return e.checked(t)


def build(e, o, mode, seed=17, induct=False):
    b = e.name
    if b == "crux":
        t = core.make(e, compact(o), mode)
        if induct:
            core.trials(e, t["obj"], t["task"])
        t["prompt"] = [dict(role="user", content=t["prompt"])]
    else:
        if b == "trip":
            task = trip(e, o)
        elif b == "fill":
            task = fill(e, o)
        else:
            if b == "omega6":
                check(o[0] == mode, "family")
                # Match the compiler's accepted JSON wrappers before computing
                # instance keys or inserting a structure into the history.
                if mode != "polygon":
                    data = payload(compact(o[1]))
                    if mode == "linear2" and isinstance(data, dict):
                        data = [data.get("coefficients"), data.get("solution")]
                    check(isinstance(data, list), "math data")
                    o = [mode, data]
            task = e.build(Root("", seed=seed), o)
        t = dict(
            obj=o,
            key=sign(task.key),
            task=task,
            prompt=e.solver_prompt(task),
            mode=mode,
        )
    t["sig"] = signature(b, t["obj"])
    hash(t["sig"][:2])
    return t


def graph(b, o):
    if b == "knights":
        g = nx.DiGraph()
        for i in range(len(o)):
            g.add_node(i, c="speaker")

        def add(p, x, side):
            v = len(g)
            g.add_node(
                v,
                c=side + ("+" if x > 0 else "-")
                if type(x) == int
                else side + {"->": "if", "<=>": "iff"}.get(x[0], x[0]),
            )
            g.add_edge(p, v)
            if type(x) == int:
                g.add_edge(v, abs(x) - 1)
            else:
                for j, y in enumerate(x[1:]):
                    add(v, y, str(j) if x[0] in ("if", "->") else "")

        for i, x in enumerate(o):
            add(i, x, "")
        return g
    if b == "erdos":
        g = nx.Graph()
        for i in range(o["n"]):
            g.add_node(i, c=str(o["query"] == "triangles" and i == o.get("node")))
        g.add_edges_from(o["edges"])
        return g
    g = nx.DiGraph()
    p, d, a, extra = o
    letters = "ABCDEFGH"
    day = 1
    for x in p:
        g.add_node(x, c=str((d[letters.index(x)], day if x in a else 0)))
        day += d[letters.index(x)] - 1
    g.add_edges_from(zip(p, p[1:]))
    g.add_edges_from(map(tuple, extra))
    return g


def graph_features(g):
    labels = {i: g.nodes[i]["c"] for i in g}
    feats = []
    for it in range(3):
        feats.extend(labels.values())
        labels = {
            i: sign(
                compact(
                    [
                        labels[i],
                        sorted(labels[j] for j in g[i]),
                        sorted(labels[j] for j in g.predecessors(i))
                        if g.is_directed()
                        else [],
                    ]
                )
            )
            for i in g
        }
    return tuple(sorted(feats))


def signature(b, o):
    if b in ("knights", "trip", "erdos"):
        g = graph(b, o)
        mode = o.get("query", "") if b == "erdos" else b
        if mode == "connected_component_number":
            mode = "components"
        feat = graph_features(g)
        return mode, feat, sign(compact([mode, feat]))
    if b == "crux":
        x = o["input"]
        typ = core.kind(x)
        return typ, tuple(o["ops"]), sign(json.dumps(o, sort_keys=True))
    if b == "fill":
        from rsi.envs.env30 import compile_program, example

        f = compile_program(o[0])
        rng = random.Random(770)
        probes = tuple(f(example(rng)) for _ in range(8))
        return (
            "fill",
            tuple(re.findall("[a-zA-Z]+", o[0])),
            sign(compact(sorted((x, f(x)) for x in o[1]))),
            probes,
        )
    f, x = o
    if f == "gcd":
        shape = tuple(x[1])
    elif f == "factors":
        shape = tuple(sorted(Counter(x).values()))
        x = sorted(x)
    elif f == "polygon":
        s = x[1]
        x = [x[0], min(s[i:] + s[:i] for i in range(len(s))), *x[2:]]
        shape = tuple(x[1]) + tuple(x[2:])
        f += "_" + x[0]
    else:
        m = x[0] if f == "linear2" else x
        shape = (len(m), len(m[0]), *(str([int(v != 0) for v in row]) for row in m))
        if f == "rank":
            import sympy

            shape += (int(sympy.Matrix(m).rank()),)
    return f, shape, sign(compact([f, x]))


def edit(a, b):
    if a == b:
        return 1.0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev = row
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
    return 1 - row[-1] / max(len(a), len(b), 1)


def exact_erdos(g,h):
    try:
        import igraph as ig
    except ImportError:
        if hasattr(nx,"vf2pp_is_isomorphic"):
            return nx.vf2pp_is_isomorphic(g,h,node_label="c")
        return nx.is_isomorphic(g,h,node_match=lambda a,b:a["c"]==b["c"])
    def make(x):
        order=list(x)
        ix={u:i for i,u in enumerate(order)}
        z=ig.Graph(n=len(order),edges=[(ix[u],ix[v]) for u,v in x.edges()])
        return z,[int(x.nodes[u]["c"]=="True") for u in order]
    l,a=make(g)
    r,b=make(h)
    return l.isomorphic_bliss(r,color1=a,color2=b)

def sims(b, a, c):
    sa, sc = a["sig"], c["sig"]
    x, y = a["obj"], c["obj"]
    same = sa[2] == sc[2]
    if b in ("erdos", "trip", "knights"):
        l, r = Counter(sa[1]), Counter(sc[1])
        struct = sum((l & r).values()) / sum((l | r).values())
        if b == "erdos":
            struct = 0.7 * struct + 0.3 * (sa[0] == sc[0])
        if same:
            same = exact_erdos(graph(b,x),graph(b,y)) if b=="erdos" else nx.is_isomorphic(
                graph(b, x), graph(b, y), node_match=lambda a, b: a["c"] == b["c"]
            )
        inst = struct
    elif b == "crux":
        struct = 0.8 * edit(sa[1], sc[1]) + 0.2 * (sa[0] == sc[0])

        def args(v):
            u = v["input"]
            u = sorted(u.items()) if type(u) == dict else list(u)
            return u + [(k, v[k]) for k in ("s", "k") if k in v]

        inst = 0.7 * struct + 0.3 * edit(args(x), args(y))
    elif b == "fill":
        struct = (
            0.4 * edit(sa[1], sc[1])
            + 0.6 * sum(i == j for i, j in zip(sa[3], sc[3])) / 8
        )
        inst = 0.7 * struct + 0.3 * edit(sorted(x[1]), sorted(y[1]))
    else:
        struct = edit(sa[1], sc[1]) if sa[0] == sc[0] else 0.0
        inst = 0.7 * struct + 0.3 * edit(compact(x), compact(y))
    return float(struct), 1.0 if same else float(inst), same
