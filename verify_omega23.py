import json
import os
import pickle
from types import SimpleNamespace as NS
from set_cycle import cycle, initial, plan
from set_env import create
from set_memory import Memory
from field_budget import BANDS
from verify_omega_p0 import CPU
from omega_lineage import validate, eval_only


class Mock(CPU):
    def generate(self, gens):
        for req, outs in zip(gens,super().generate(gens),strict=True):
            if req.n==8 and req.max_tokens==2048:
                z = self.r.randrange(9)
                outs=[(ids, r"\boxed{1}" if i<z else r"\boxed{0}", False) for i,(ids,_,_) in enumerate(outs)]
            yield outs


def check(arm):
    os.environ["INA_OMEGA_VERSION"]=arm
    env = create("omega6",None)
    env.grade = lambda t,s:NS(correct=s==r"\boxed{1}")
    policy = Mock()
    policy.json_body = "invalid"
    memory = Memory()
    frontier=initial(env)
    history=[]
    for r in range(1,14):
        if r == 7:
            memory,frontier = pickle.loads(pickle.dumps((memory,frontier)))
        samples,z = cycle(policy,env,NS(world=1),r,lambda _:None,
                          29997-plan(True,r-1),frontier,memory,scoped=True)
        assert z["unique"] == plan(True,r)-plan(True,r-1)
        assert z["band"] == BANDS["omega6"][(r-1)%6]
        assert all(abs(sum(t.weight for t in group)-1)<1e-6 for group in samples)
        assert z["solver_samples"]==8*z["unique"]
        frontier=z["next_frontier"]
        history.append(dict(round=r,**z))
    validate(json.loads(json.dumps(history)),arm)
    print(arm,len(history),len(memory.family_parents))
    return history

if __name__=="__main__":
    a,b=check("v2"),check("v3")
    for x,y in zip(a,b):
        assert x["next_frontier"]==y["next_frontier"]
        for left,right in zip(x["sets"],y["sets"]):
            assert [t["reward"] for t in left["items"]]==[t["reward"] for t in right["items"]]
    assert any(x["future"]!=y["future"] for x,y in zip(a,b))
    sc=NS(max_num_seqs=256)
    sched=NS(scheduler_config=sc,num_cumulative_preemption=9)
    p=NS(backend=NS(llm=NS(llm_engine=NS(scheduler=[sched]))))
    with eval_only(p) as z:
        assert sc.max_num_seqs==24
    assert z["eval_preemptions"]==0 and sc.max_num_seqs==256
    try:
        with eval_only(p):
            sched.num_cumulative_preemption+=1
    except AssertionError:
        assert sc.max_num_seqs==256
    else:
        raise AssertionError("missed preemption")
    print("PASS")
