"""Deterministic checks for paired baselines, frontier carry, sampling and role mass."""

import json
from rsi.core.comm import Solo
from rsi.envs.ina_crux import FreeCrux
from rsi.testing import CharTokenizer
from window_core import AGENTS, PLAN, BUDGET, initial, cycle, compare
from ina_core import compact, quality


class Script(CharTokenizer):
    def __init__(self):
        self.i = 0
        self.answers = 0

    def render(self, p):
        return self.apply_chat_template(p)

    def select(self, i):
        self.a = i

    def generate(self, reqs):
        result = []
        for req in reqs:
            if req.n == 1:
                assert "Your 8 final answers" in req.prompt
                self.i += 1
                t = compact(
                    dict(input=[self.i % 40 + 3, self.a + 2, 7], ops=["reverse"])
                )
                if self.i % 11 == 0:
                    t = "{}"
                batch = [t]
            else:
                assert req.n == 8 and "Your 8 final answers" not in req.prompt
                self.answers += 1
                batch = [
                    '["reverse"]' if i < (self.answers % 8) else "[]" for i in range(8)
                ]
            result.append([(self.encode(t), t, False) for t in batch])
        return result


def run(r, frontier):
    p = Script()
    env = FreeCrux("grammar")
    ss, row = cycle(p, env, Solo(), r, p.select, BUDGET - PLAN[r - 1][0], frontier)
    n = len(frontier)
    assert row["unique"] == p.answers == n * 9
    assert row["proposals"] == p.i
    assert len(row["next_frontier"]) == PLAN[r][1]
    pool = {}
    for root, chain in zip(frontier, row["branches"], strict=True):
        assert all(t["obj"] == root["obj"] for t in chain["roots"])
        assert [t["solver"] for t in chain["roots"]] == [0, 1, 2]
        assert len(set(t["key"] for t in chain["roots"])) == 1
        for i in AGENTS:
            b, c = (i + 1) % 3, (i + 2) % 3
            t = chain["second"][b]
            u = chain["first"][b]
            assert t["parent"] == chain["first"][i]["id"]
            assert t["solver"] == u["solver"] == c
            assert chain["future"][i] == quality(t["hits"]) - quality(u["hits"])
            pool[t["id"]] = t["obj"]
    for t in row["next_frontier"]:
        assert pool[t["id"]] == t["obj"]
    for i, s in enumerate(ss):
        assert sum(t.role == "answer" for t in s) == 24 * n
        for role in ("answer", "problem"):
            assert abs(sum(t.weight for t in s if t.role == role) - 0.5) < 1e-6
        assert (
            abs(
                sum(t.advantage for t in s if t.role == "problem")
                - sum(c["future"][i] for c in row["branches"])
            )
            < 1e-6
        )
    return json.loads(json.dumps(row))


def test():
    assert PLAN[:4] == [(0, 1), (9, 3), (36, 7), (99, 7)]
    assert PLAN[-1] == (29997, 0)
    frontier = initial()
    for r in range(1, 7):
        row = run(r, frontier)
        if r == 3:
            assert any(row["future"])
            assert row == run(r, json.loads(json.dumps(frontier)))
        frontier = row["next_frontier"]
    last = run(len(PLAN) - 1, frontier[: PLAN[-2][1]])
    assert last["next_frontier"] == []
    # A deliberately asymmetric fixture catches reversed and averaged controls.
    first = {
        (i, 0): dict(
            q=[0, 0.75, 1][i],
            id=str(i),
            author=i,
            solver=(i + 1) % 3,
            parent="x",
            ancestor="x",
        )
        for i in AGENTS
    }
    second = {
        (i, 0): dict(
            q=[1, 0.5, 0][i],
            author=i,
            solver=(i + 1) % 3,
            parent=str((i - 1) % 3),
            ancestor="x",
        )
        for i in AGENTS
    }
    assert [compare(first, second, i, 0) for i in AGENTS] == [-0.25, -1, 1]
    second[1, 0]["ancestor"] = "other"
    try:
        compare(first, second, 0, 0)
    except AssertionError:
        pass
    else:
        raise AssertionError("accepted a mismatched ancestor")
    print("WINDOW_OK", len(PLAN) - 1, PLAN[-2:], row["induction"])


if __name__ == "__main__":
    test()
