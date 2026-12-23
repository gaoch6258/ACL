"""Offline invariants for proposal, type guards, and per-benchmark accounting."""
import json
import random
from collections import Counter
from field_env import ENVS,make_root,build
from field_budget import SLOTS,BANDS,schedule
from rsi.core.types import InvalidProposal

def check_all():
    for b, cls in ENVS.items():
        env=cls()
        plan=schedule(b)
        totals=Counter()
        assert len(plan)==SLOTS[b] and len(plan)%4==0
        for group, quota in plan:
            totals[group]+=quota
        assert set(totals)==set(BANDS[b])
        assert max(totals.values())-min(totals.values())<=1
        assert sum(totals.values())==30000
        for band in BANDS[b]:
            root=make_root(env,band,17)
            assert root.choice is None
            for obj in (None,{},[],root.meta["demo"]):
                try: build(env,root,json.dumps(obj))
                except InvalidProposal: pass
                else: raise AssertionError((b,band,obj))
            if b=="knights":
                rng=random.Random(42)
                for _ in range(200):
                    obj=[[rng.choice(["if","iff","and","or"]),rng.randint(1,band),-rng.randint(1,band)] for _ in range(band)]
                    try: build(env,root,json.dumps(obj));break
                    except InvalidProposal: pass
                else: raise AssertionError(band)
            elif b=="crux":
                obj=dict(input=dict(L=[2,1],S="ab",W=["go","it"],D={"x":1})[band],ops=["len"])
            elif b=="erdos":
                n=band[1]
                obj=dict(n=n,edges=[[i,i+1] for i in range(n-1)],node=0)
            else:
                obj=dict(gcd=[7,[1,2]],factors=[2,3],det=[[1,2],[3,4]],rank=[[1,2],[3,4]],
                         linear2=[[[1,2],[3,4]],[1,2]],polygon=["max","RBBRRB"])[band]
            text=json.dumps(obj)
            assert text.startswith(root.meta["prefill"])
            task=build(env,root,text)
            assert task.key and task.meta["band"]==band
            wrong=next(x for x in BANDS[b] if x!=band and (b!="erdos" or x[1]!=band[1]))
            if b!="omega6":
                try:build(env,make_root(env,wrong,17),text)
                except InvalidProposal: pass
                else:raise AssertionError("band constraint ignored")
        print(b,len(plan),"slots,",len(totals),"bands,",sum(totals.values())*8,"solver completions")
if __name__=="__main__":
    check_all()
