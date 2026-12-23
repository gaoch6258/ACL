"""CPU-only regression: synthetic policy, real task builders and credit assignment."""
import json, os, random
from types import SimpleNamespace
from unittest.mock import patch
from field_base import BaseKnights
from set_cycle import cycle, initial, plan
from set_env import create
from set_memory import Memory
from ina_study import verify_round, guidance
from field_budget import BANDS

class Fake:
    def __init__(self):
        self.rng = random.Random(114)
        self.paired = self.edits = 0

    def encode(self, s):
        return list(s.encode())

    def render(self, s):
        return s if isinstance(s,str) else s[0]["content"]

    def allowed(self, c):
        return list(map(ord,c.options))

    def generate(self, gens):
        for g in gens:
            if "Revise the single problem" in g.prompt:
                self.paired += 1
                x=g.prompt.split("Your attempts: ")[1].split("\n")[0]
                assert len(json.loads(x))==1
            if "Act as a puzzle editor" in g.prompt:
                self.edits+=1
            def draw():
                if g.choice:
                    t="".join(self.rng.choices(g.choice.options,k=g.max_tokens))
                elif g.max_tokens==384:
                    t="invalid"
                    if self.band=="L" and self.rng.randrange(3)==1:
                        t = f'[{self.rng.randrange(42)},2,0],"ops":["reverse"]}}'
                else:
                    t=str(self.rng.randrange(2))
                return self.encode(t),t,False
            yield [draw() for _ in range(g.n)]


def check(bench, window, name):
    e=BaseKnights() if bench=="knights" else create(bench,None)
    e.grade=lambda task,s:SimpleNamespace(correct=int(s))
    policy=Fake()
    memory=Memory()
    frontier=initial(e) if window else None
    differences=0
    total=0
    with patch.dict(os.environ, INA_STUDY=name):
        for r in range(1,2*len(BANDS[bench])+1):
            policy.band=BANDS[bench][(r-1)%len(BANDS[bench])]
            samples,z=cycle(policy,e,SimpleNamespace(world=1),r,lambda _:None,30000,frontier,memory,scoped=True)
            assert z["solver_samples"]==8*(plan(window,r)-plan(window,r-1))
            verify_round(json.loads(json.dumps(z)),name)
            for actor,ss in enumerate(samples):
                probs=iter(s for s in ss if s.role=="problem")
                for g in z["sets"]:
                    if g["author"]!=actor: continue
                    for t in g["items"]:
                        assert next(probs).advantage==t["adv"]
                    for _ in range(g["trained_rejects"]):next(probs)
                    differences+=int(len(set(g["future"]))>1)
                assert next(probs,None) is None
            assert sum(s.role=="answer" for ss in samples for s in ss)==z["solver_samples"]
            total+=z["unique"]
            frontier=z["next_frontier"]
    assert (policy.paired>0)==(name=="peritem")
    assert (policy.edits>0)==(name=="edit")
    assert (differences>0)==(name=="peritem" or not window)
    print("PASSED",bench,name,window,r,total,differences)


if __name__=="__main__":
    for hits in (0,4,8):
        s=guidance(5,[dict(correct_out_of_8=hits)],[],False)
        assert ("simplify" if hits==0 else "increase" if hits==8 else "partial success") in s
    for w in (False,True):check("knights",w,"edit")
    for name in ("nofuture","peritem"):check("crux",True,name)

    # Check identical solver inputs and proposal tokens under the no-future switch.
    # Run twice at the same seed with only the training coefficient changed.
    runs=[]
    for switch in ("nofuture", "reference"):
        env=create("crux",None)
        env.grade=lambda task,s:SimpleNamespace(correct=int(s))
        p=Fake()
        p.band="L"
        with patch("set_cycle.selected",return_value=switch):
            runs.append(cycle(p,env,SimpleNamespace(world=1),1,lambda _:None,30000,initial(env),Memory(),scoped=True))
    (off,raw),(on,base)=runs
    assert raw["future"]==base["future"] and any(raw["future"])
    changed=0
    for a,b in zip(off,on,strict=True):
        for x,y in zip(a,b,strict=True):
            assert (x.prompt_ids,x.completion_ids,x.weight,x.allowed_ids,x.role)==(y.prompt_ids,y.completion_ids,y.weight,y.allowed_ids,y.role)
            if x.advantage!=y.advantage:
                assert x.role=="problem"
                changed+=1
    assert changed==sum(v!=0 for v in raw["future"])
    print("PASSED matched nofuture",changed)
