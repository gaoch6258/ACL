import json, os, pickle
from types import SimpleNamespace
from verify_omega_p0 import CPU
from set_env import create
from set_cycle import cycle, initial, plan
from set_memory import Memory
from ancestor import validate

class Fake(CPU):
    def render(self,s):return s if isinstance(s,str) else super().render(s)
    json_body = 'bad'
    def generate(self, gens):
        for req, result in zip(gens, super().generate(gens), strict=True):
            if not req.choice and req.max_tokens!=384:
                prob=self.r.random()
                result=[([50],"correct" if prob>self.r.random() else "wrong",False) for _ in result]
            yield result

def check(arm):
    os.environ["INA_ANCESTOR"]=arm
    env=create("knights",None)
    env.grade=lambda t,x:SimpleNamespace(correct=x=="correct")
    p=Fake()
    memory=Memory()
    f=initial(env)
    live=0
    for r in range(1,13):
        ss,z=cycle(p,env,SimpleNamespace(world=1),r,lambda _:None,29997-plan(True,r-1),f,memory,scoped=True)
        f=z["next_frontier"]
        assert z["unique"]==(27 if r==1 else 54) and z["solver_samples"]==8*z["unique"]
        validate(json.loads(json.dumps(dict(z,round=r))),arm)
        a=z["ancestry"]
        actions=[(i,t) for i,s in enumerate(ss) for t in s if t.allowed_ids and len(t.allowed_ids)<=4]
        if a and a["applied"]:
            (i,t),=actions
            assert i==a["agent"] and t.advantage==a["delta"] and t.role=="problem"
            assert t.completion_ids==[t.allowed_ids[a["chosen"]]]
            live+=1
        else:assert not actions
        assert all(abs(sum(t.weight for t in s if t.role=="problem")-.5)<1e-6 for s in ss)
        assert sum(v["count"] for v in memory.archive.values())==24+48*(r-1)
        memory=pickle.loads(pickle.dumps(memory))
    assert (live>0)==(arm=="learned")
    print(arm,live,len(memory.archive))

if __name__=="__main__":
    check("learned")
    check("random")
