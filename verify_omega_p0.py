"""CPU regression test using real compilers, deterministic synthetic token streams."""
import json, random
from types import SimpleNamespace

from set_cycle import cycle, initial, plan
from set_env import create, build
from set_memory import Memory
import omega_coverage as cov


class CPU:
    def __init__(self):
        self.r = random.Random(471)
    def encode(self, s):
        return list(s.encode())
    def render(self, s):
        return s[0]["content"]
    def allowed(self, choice):
        return list(map(ord,choice.options))
    def generate(self, gens):
        for g in gens:
            def draw():
                if g.choice:
                    t = "".join(self.r.choices(g.choice.options,k=g.max_tokens))
                elif g.n == 8 and g.max_tokens == 384:
                    t = self.json_body if self.r.randrange(2) else "bad"
                else:
                    t = r"\boxed{0}"
                return self.encode(t),t,False
            yield [draw() for _ in range(g.n)]


def check():
    env = create("omega6",None)
    policy = CPU()
    example = dict(gcd=[1,[3,5]],factors=[2,5,7],det=[[3,4],[1,5]],
                   rank=[[1,1,3],[2,2,6],[2,1,5]],polygon=["count","?RB?B"],
                   linear2=[[[2,1],[1,3]],[2,6]])
    for window in (False, True):
        memory = Memory()
        frontier = initial(env) if window else None
        for r in range(1,13):
            from field_budget import BANDS; band = BANDS["omega6"][(r-1)%6]
            policy.json_body = json.dumps(example[band])[1:]
            samples, state = cycle(policy,env,SimpleNamespace(world=1),r,lambda _:None,
                                   30000,frontier,memory,scoped=True)
            assert state["unique"] == plan(window,r)-plan(window,r-1)
            assert state["solver_samples"] == 8*state["unique"]
            assert state["channels"]["json_accepted"] > 0
            assert state["channels"]["digits_accepted"] > 0
            for rec in state["sets"]:
                labels = []
                for item in rec["items"]:
                    task = build(env, item["obj"],band)["task"]
                    labels.append(cov.matches(band,item["obj"][1],task))
                assert set(cov.SLOTS[band]).issubset(labels)
                assert len(labels) == 4
            frontier = state["next_frontier"]
            if window is False: assert frontier is None
            print(window,r,band,state["unique"],state["coverage"])
    print("OK")


if __name__ == "__main__":
    check()
