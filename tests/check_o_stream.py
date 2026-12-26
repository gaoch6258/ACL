import itertools, random, json
from types import SimpleNamespace as NS
from rsi.policy.backend import bounded_rollout
from verify_native import Stream, Memory, cycle, create, guards
from omega_edits import ARMS, EDIT


def verify_queue():
    class Engine:
        def __init__(self):
            self.pending={}
        def has_unfinished_requests(self):
            return bool(self.pending)
        def add_request(self,name,prompt,p,lora_request):
            assert p.n == 8 and lora_request == 'C'
            self.pending[name]=[prompt,[1,2,3,5,7,9,11,14+prompt%7]]
            assert sum(sum(x>0 for x in v) for _,v in self.pending.values())<=24
        def step(self):
            out=[]
            for name,(prompt,v) in reversed(list(self.pending.items())):
                v[:]=[x-1 for x in v]
                done=max(v)<=0
                if done: del self.pending[name]
                out.append(NS(request_id=name,finished=done,prompt=prompt,
                    outputs=[NS(finish_reason="stop" if x<=0 else None) for x in v]))
            return out
    for count in (12,48):
        out,peak,refills=bounded_rollout(Engine(),list(range(count)),[NS(n=8)]*count,'C',
            itertools.count(),lambda:None)
        assert peak==24 and refills>0 and [x.prompt for x in out]==list(range(count))


def replay(arm,stream):
    mem=Memory()
    env=create("omega6",None)
    rng=random.Random(31)
    env.grade=lambda t,s:NS(correct=rng.randrange(2),answer_key=rng.randrange(3))
    p=Stream()
    p.backend=NS(calls=0,omega_stream=stream)
    results=[]
    for r in range(1,8):
        samples,z=cycle(p,env,NS(world=1),r,lambda _:None,30000,mem,arm)
        assert len(samples[2])==384 and z['solver_samples']==480
        if arm in EDIT:
            assert z['channels']['edits_masked']==96
            assert all(s.allowed_ids and len(s.allowed_ids)==10 for s in samples[1]
                       if len(s.completion_ids)==8 and all(48<=t<=57 for t in s.completion_ids))
        results.append((samples,json.dumps(z,sort_keys=True)))
    return results


if __name__=='__main__':
    guards()
    verify_queue()
    for a in ARMS:
        assert replay(a,False)==replay(a,True)
        print(a,"replay OK",flush=True)
