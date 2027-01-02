"""Exercise the real policies' matrix/credit plumbing with synthetic CPU draws."""

from types import SimpleNamespace as NS
import json, random, math, pickle
from unittest.mock import patch
from verify_native import Stream, create, Memory, BaseKnights
from triangle_cycle import cycle, steps, widths, routes
import explore


def test(bench, n):
    def generate(policy, gens, mode, seed, numeric, c):
        if mode == "E3" and not numeric:
            c["vd_samples"] += 1
            c["vd_calls"] += 1
        return policy.generate(gens)

    env = BaseKnights(data_dir=None) if bench == "knights" else create(bench, None)
    rand = random.Random(49)
    env.grade = lambda task, text: NS(correct=rand.randrange(2), answer_key=0)
    p = Stream()
    p.backend = NS(omega_stream=True, calls=0)
    mem = Memory()
    with patch.object(explore, "draws", generate):
        for r in (1, 2, 3, 4, 5, 6, 7, 10, 41, 77):
            if r == 3:
                mem = pickle.loads(pickle.dumps(mem))
            samples, s = cycle(p, env, r, lambda i: None, mem, n)
            assert len(samples[2]) == 384 and s["solver_samples"] == 8 * sum(widths(n))
            json.dumps(s, allow_nan=False)
            if n == 3:
                continue
            if bench == "knights" and r >= 6:
                assert mem.f2_cases
            if bench == "omega6":
                assert all(t["obj"][0] == s["band"] for g in s["sets"] for t in g["items"])
            for k in range(3):
                layers = []
                for i in [0] + steps(n):
                    layers.append(
                        [
                            t
                            for row in s["sets"]
                            if row["chain"] == k and row["author"] == i
                            for t in row["items"]
                        ]
                    )
                assert [len(l) * 3 for l in layers] == widths(n)
                top = {(x["row"], x["col"]): x for x in layers[-1]}
                for d, layer in enumerate(layers):
                    assert all(x["solver"] == (steps(n) + [2])[d] for x in layer)
                    for row, x in enumerate(layer):
                        if d:
                            key = x["row"], x["col"]
                            if x["self_edit"]:
                                assert x["parent_key"] is None
                            elif d == 1:
                                assert x["parent_key"] == layers[0][x["row"]]["key"]
                            else:
                                assert (
                                    x["parent_key"]
                                    == next(
                                        u
                                        for u in layers[d - 1]
                                        if (u["row"], u["col"]) == key
                                    )["key"]
                                )
                            assert (
                                len(
                                    {
                                        u["draft_key"]
                                        for u in layer
                                        if u["col"] == x["col"]
                                    }
                                )
                                == 1
                            )
                        if d == n - 2:
                            continue
                        for pair in [x] if d else x["pairs"]:
                            col = pair["col"]
                            q = top[x["row"] if d else row, col]["utility"]
                            controls = [
                                u
                                for u in top.values()
                                if u["start"] == d + 1 and u["col"] == col
                            ]
                            if not controls:
                                assert n == 6 and pair["future"] is None
                            else:
                                assert math.isclose(
                                    pair["future"] * pair["propensity"],
                                    q - controls[0]["utility"],
                                    abs_tol=1e-8,
                                )
    print(bench, n, widths(n), "OK", flush=True)


if __name__ == "__main__":
    for bench in ("crux", "erdos", "knights", "omega6"):
        for n in range(3, 7):
            test(bench, n)
