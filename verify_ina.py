from ina_core import *
from rsi.envs.ina_crux import FreeCrux
from rsi.testing import CharTokenizer, ThreadComm
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import tempfile

env = FreeCrux("grammar")


def task(mode, obj):
    return make(env, compact(obj), mode)


obj = dict(input=[3, 5, 9], ops=["reverse", "sum"])
assert correct(env, task("code_o", obj), "17")
assert not correct(env, task("code_o", obj), "18")
assert correct(env, task("code_i", obj), "[17]")
assert not correct(env, task("code_i", obj), "[18]")
assert correct(env, task("code_f", obj), '["sum"]')
assert not correct(env, task("code_f", obj), '["len"]')
assert not correct(env, task("code_f", obj), '["eval"]')
assert quality(4) == 1 and quality(0) == quality(8) == 0


class Script(CharTokenizer):
    def __init__(self, r):
        self.r = r
        self.idx = 0

    def select(self, i):
        self.a = i

    def render(self, p):
        return self.apply_chat_template(p)

    def generate(self, reqs):
        out = []
        for req in reqs:
            batch = []
            for i in range(req.n):
                self.idx += 1
                if req.max_tokens == 192:
                    child = "Your 8 final answers" in req.prompt
                    if child:
                        assert "correct" in req.prompt or "wrong" in req.prompt
                    ops = ["reverse"] if child else ["sort"]
                    s = compact(
                        dict(input=[self.idx % 50, 1 + self.a, 2 + self.r], ops=ops)
                    )
                    if self.idx % 13 == 0:
                        s = "{}"
                else:
                    assert "Your 8 final answers" not in req.prompt
                    if "Infer a typed" in req.prompt:
                        s = '["reverse"]' if i < 4 else '["sort"]' if i == 5 else "[]"
                    else:
                        s = "[2,1,1]"
                batch.append((self.encode(s), s, False))
            out.append(batch)
        return out


def test(round_no, world):
    board = {}

    def rank(r):
        p = Script(r)
        return cycle(p, env, ThreadComm(r, world, board), round_no, p.select, 30000)

    with ThreadPoolExecutor(world) as pool:
        o = list(pool.map(rank, range(world)))
    stats = o[0][1]
    assert all(stats == t[1] for t in o)
    for i in range(3):
        ss = sum((t[0][i] for t in o), [])
        assert sum(s.role == "answer" for s in ss) == 160
        assert abs(sum(s.weight for s in ss) - 1) < 1e-6
        assert all(math.isfinite(s.advantage) for s in ss)
        if round_no == 3:
            assert all(
                s.advantage > 0
                for s in ss
                if s.role == "problem"
                and "Your 8 final" not in "".join(map(chr, s.prompt_ids))
                and len(s.completion_ids) > 4
            )
    for t in stats["branches"]:
        i, j = t["parent_id"]
        assert t["parent"]["author"] == i and t["parent"]["solver"] == (i + 1) % 3
        assert all(
            c["solver"] == (i + 2) % 3 and c["author"] == (i + 1) % 3
            for c in t["children"]
        )
        assert (
            t["future"]
            == mean([c["q"] for c in t["children"]]) - stats["base"][(i + 1) % 3]
        )
    print(
        stats["mode"],
        stats["unique"],
        stats["solver_samples"],
        stats["invalid"],
        stats["future"],
    )


for world in (1, 2):
    for i in range(1, 4):
        test(i, world)
print("INA_OK")
