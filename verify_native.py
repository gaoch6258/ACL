from types import SimpleNamespace
import random, json
from field_budget import BANDS
from set_memory import Memory
from set_env import create
from field_base import BaseKnights
from native_cycle import cycle, ARMS, ROLES
from verify_omega_p0 import CPU

class Stream(CPU):
    json_body="bad"
    backend=SimpleNamespace(calls=0)
    def render(self,s):
        return s if isinstance(s,str) else s[0]["content"]

def test():
    for bench,bands in BANDS.items():
        for arm,(cross,gap,special) in ARMS.items():
            if arm=="V7" and bench not in ("crux","omega6"):continue
            m=Memory()
            e=BaseKnights(data_dir=None) if bench=="knights" else create(bench,None)
            grade=lambda task,s:SimpleNamespace(correct=rng.randrange(2),answer_key=rng.randrange(4))
            rng=random.Random(51)
            e.grade=grade
            e.grade_probe=lambda t,s,p:grade(t,s)
            for r in range(1,len(bands)+2):
                def progress(rows,held):
                    assert len(rows)==288 and len(held)==12
                    assert not {id(x) for x in rows}&{id(x) for t,a in held for x,v in a}
                    for i,(t,a) in enumerate(held):
                        if 0<t["hits"]<8:t["gain"]=i*.001
                    return .01
                samples,z=cycle(Stream(),e,SimpleNamespace(world=1),r,lambda i:None,30000,m,arm,progress=progress)
                assert len(z["future"])==12 and z["unique"]==60 and z["solver_samples"]==480
                assert len(z["sets"])==15 and bool(z["channels"].get("probe_samples"))==gap
                assert sum(t.get("self_edit",0) for b in z["sets"] for t in b["items"])==12*cross
                assert sum(s.role=="answer" for a in samples for s in a)==(384 if special else 480)-8*z["channels"].get("held",0)
                for i,a in enumerate(samples):
                    assert {s.role for s in a}==({ROLES[i]} if special else set(ROLES))
                c=z["channels"]
                if arm=="V1" and r>len(bands):assert c["decisions"]==12
                if arm in ("V3","V5"):assert sum(v for k,v in c.items() if k.startswith("mask_"))==48
                if arm=="V5":assert c["consensus_full"]+c["consensus_half"]==480
                if c.get("held"):assert c["paired"]>0
                json.dumps(z,allow_nan=False)
            print(bench,arm,"ok",flush=True)
if __name__=="__main__":test()

def guards():
    from rsi.policy.backend import native_spans,Request,VLLMBackend
    from rsi.policy.learner import Learner
    from rsi.core.comm import Comm
    import torch
    reqs=[Request([1],8,4095)]*7
    assert native_spans(reqs)==[(0,3),(3,6),(6,7)]
    assert native_spans([Request([1],1,30,greedy=True)]*800)==[(0,800)]
    for req in [Request([1],25,20),Request([1],8,4096)]:
        try: native_spans([req])
        except ValueError: pass
        else: raise AssertionError
    b=VLLMBackend.__new__(VLLMBackend)
    b.scheduler=SimpleNamespace(num_cumulative_preemption=1)
    try: b.check_preemption()
    except RuntimeError: pass
    else: raise AssertionError
    l=Learner.__new__(Learner)
    l.params={"x":torch.nn.Parameter(torch.zeros(3))}
    l.fast=True
    l._role_grads={r:{"x":torch.eye(3)[i]*(i+1)} for i,r in enumerate(ROLES)}
    l._role_weight=dict(zip(ROLES,[1,11,170]))
    l.role_shares=dict(zip(ROLES,[.25,.25,.5]))
    l._balance(Comm())
    assert torch.allclose(l.params["x"].grad,torch.tensor([.25,.25,.5]))
    print("limits, preemption detection and role gradients OK")
if __name__=="__main__":guards()
