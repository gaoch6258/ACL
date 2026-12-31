"""CPU exercise of all task modes and both credit rules, using real verifiers."""

import json, random, sys
from pathlib import Path
from rsi.testing import CharTokenizer
from rsi.core.comm import Solo
import ina_tasks as tasks
import ina_core, window_core


class Script(CharTokenizer):
    def __init__(self, env):
        self.r = random.Random(738)
        self.env = env
        self.answers = {}
        native = env.solver_prompt

        def record(t):
            p = native(t)
            self.answers[self.render(p)] = t.gold
            return p

        env.solver_prompt = record

    def render(self, p):
        return p if type(p) == str else self.apply_chat_template(p)

    def select(self, i):
        self.a = i

    def allowed(self, c):
        return list(map(ord, c.options))

    def generate(self, reqs):
        batches = []
        for req in reqs:
            batch = []
            for i in range(req.n):
                if req.prompt in self.answers:
                    assert req.n == 8 and req.max_tokens == 2048
                    g = self.answers[req.prompt]
                    s = (
                        (
                            ("Reasoning.</think>\n<answer>" + g + "</answer>")
                            if self.env.name == "knights"
                            else "\\boxed{" + str(g) + "}"
                        )
                        if i < 4
                        else "?"
                    )
                elif req.choice:
                    s = "".join(self.r.choices("ABCD", k=req.choice.length))
                else:
                    n = self.r.randint(2, 18)
                    row = {
                        "knights": [["and", 2, -3], -1, 2]
                        + [self.r.choice([1, -1, 2, -2, 3, -3]) for _ in range(2)],
                        "gcd": [n, [n, 2]],
                        "factors": self.r.sample([2, 3, 5, 7, 11, 13, 17, 19], 3),
                        "rank": [[n, 2], [3, 5]],
                        "det": [[n, 2], [3, 5]],
                        "linear2": [[[n, 1], [1, 2]], [3, n]],
                    }[self.mode]
                    s = json.dumps(row) if self.r.random() > 0.12 else "{}"
                batch.append((self.encode(s), s, False))
            batches.append(batch)
        return batches


def verify(name, root):
    env = tasks.create(
        name,
        None if root is None else (root / "knights" if name == "knights" else root),
    )
    if root is not None:
        for k, n in tasks.SIZES[name].items():
            assert len(env.holdout(k)) == n
    policy = Script(env)
    frontier = tasks.seed(name)
    for r in range(1, 8):
        modes = tasks.modes(env)
        policy.mode = modes[(r - 1) % len(modes)]
        for window in (False, True):
            args = (policy, env, Solo(), r, policy.select)
            if window:
                n = 9 * len(frontier)
                ss, row = window_core.cycle(
                    *args, window_core.BUDGET - window_core.PLAN[r - 1][0], frontier
                )
                assert row["frontier"] == frontier
                frontier = row["next_frontier"]
            else:
                n = 60
                ss, row = ina_core.cycle(*args)
            assert row["unique"] == row["mixed"] == n, (r, window, row["mixed"], n)
            assert row["mode"] == policy.mode
            for group in ss:
                assert abs(sum(t.weight for t in group) - 1) < 1e-6
                assert all(
                    (t.allowed_ids is not None)
                    == (t.role == "problem" and policy.mode == "polygon")
                    for t in group
                )
            assert row["future"] == [0.0, 0.0, 0.0]
    print(name, "OK, both protocols and cross-window replay")


if __name__ == "__main__":
    for name in ("knights", "omega6"):
        verify(name, Path(sys.argv[1]) if len(sys.argv) > 1 else None)
