"""Test program semantics, alternate inverses, hidden examples, and subtraction with nonuniform controls."""

from ina_core import *
from rsi.envs.ina_crux import FreeCrux
from rsi.envs.ina_crux import TABLE

env = FreeCrux("grammar")
tested = Counter()
for (src, op), (dst, _, arg) in TABLE.items():
    x = {
        "L": [2, 7, 1, 6],
        "I": [7, 5, 1],
        "W": ["abc", "Hello", "XX"],
        "S": "ax x123 bC",
        "D": {"a": 2, "b": 6},
    }[src]
    obj = {"input": x, "ops": (["sum"] if src == "I" else []) + [op]}
    if arg:
        obj[arg] = {"s": "x", "k": 2}[arg]
    for mode in MODES:
        try:
            p = make(env, compact(obj), mode)
        except ValueError as exc:
            if mode != "code_f" or str(exc) != "constant or insufficient examples":
                raise
            tested["filtered"] += 1
            continue
        answer = {
            "code_o": p["task"].gold,
            "code_i": repr(x),
            "code_f": compact(obj["ops"]),
        }[mode]
        assert correct(env, p, "<answer>" + answer + "</answer>"), (src, op, mode)
        assert not correct(env, p, "<answer>invalid!</answer>")
        if mode == "code_f":
            assert len(p["pairs"]) == 8
            assert len(set(repr(z[0]) for z in p["pairs"])) == 8
            assert p["pairs"] == make(env, compact(obj), mode)["pairs"]
        tested[mode] += 1
print("Verifier:", dict(tested))
p = make(env, compact(dict(input=[1, 2], ops=["sum"])), "code_f")
assert correct(env, p, '["reverse","sum"]')
p["pairs"][-1] = (p["pairs"][-1][0], "999")
assert not correct(env, p, '["sum"]')
ps = {
    (i, j): dict(q=[0.0, 1.0, 0.75][i], solver=(i + 1) % 3)
    for i in range(3)
    for j in range(4)
}
cs = {
    (i, j, k): dict(q=0.5, author=(i + 1) % 3, solver=(i + 2) % 3)
    for i, j in ps
    for k in range(4)
}
base, adv = credit(ps, cs)
assert [adv[i, 0] for i in range(3)] == [-0.5, -0.25, 0.5]
print("Asymmetric ring baselines and hidden example checks passed")
