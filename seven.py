"""Mechanisms for the seven-arm run. No held-out benchmark labels are used."""
import json, math, random, time
from collections import Counter
from rsi.core.types import Choice
from rsi.policy.policy import Gen


def choose(policy,refs):
    if not refs:
        return [(None,None)]*4
    while refs:
        rows=[dict(id=i+1,exercise=z["obj"],hits=z["hits"],generation=z["depth"]) for i,z in enumerate(refs)]
        s=("Choose an exercise to evolve into a useful inspiration for a peer. Aim for partial "
           "success out of eight and improvements over the peer's self-edit. Choose 0 to start fresh "
           "or an ID to inherit. Output one digit.\n"+json.dumps(rows,separators=(",",":")))
        prompt=policy.render([dict(role="user",content=s)])
        ids=policy.encode(prompt)
        if len(ids)<4096:break
        refs=refs[:-1]
    if not refs:raise ValueError("no parent fits")
    choice=Choice(tuple("01234"[:len(refs)+1]),1)
    (out,)=policy.generate([Gen(prompt,4,1,choice,.8)])
    return [([None,*refs][int(t)],(ids,tok,policy.allowed(choice))) for tok,t,_ in out]


def motifs(name,o):
    if name=="crux":return o["ops"]
    if name=="knights":
        def walk(x):
            if isinstance(x,(tuple,list)):
                return [str(x[0])]+[v for y in x[1:] for v in walk(y)]
            return ["neg" if x<0 else "pos"]
        return [v for x in o for v in walk(x)]
    if name=="erdos":
        deg=Counter(v for edge in o["edges"] for v in edge)
        return [deg[i] for i in range(o["n"])]
    kind,x=o
    if kind=="gcd":return [min(8,v) for v in x[1]]
    if kind=="factors":return [(min(6,len(str(v))),n) for v,n in Counter(x).items()]
    if kind=="polygon":return [x[1][i:i+2] for i in range(len(x[1])-1)]
    return [(sum(v<0 for v in row),row.count(0)) for row in (x[0] if kind=="linear2" else x)]


def weights(keys,rng):
    idx=rng.sample(range(8),8)
    w=[.5]*8
    for half,other in [(idx[:4],idx[4:]),(idx[4:],idx[:4])]:
        c=Counter(keys[i] for i in half if keys[i] is not None)
        if sum(c.values())>=3 and max(c.values())==2:
            for i in other:w[i]=1.
    return w


def progress_update(b,held,step):
    import torch
    from statistics import fmean
    mixed=[(t,rows) for t,rows in held if 0<t["hits"]<8]
    @torch.no_grad()
    def score():
        b.model.eval()
        scores={}
        for batch in b.batches([s for _,rows in mixed for s,v in rows]):
            lp,mask=b._forward(b._inputs(batch))
            vals=(lp.sum(1)/mask.sum(1)).tolist()
            assert all(map(math.isfinite,vals))
            scores.update((id(s),val) for s,val in zip(batch,vals,strict=True))
        return [fmean(scores[id(s)] for s,v in rows if v)-
                fmean(scores[id(s)] for s,v in rows if not v) for _,rows in mixed]
    start=time.monotonic()
    mode=b.model.training
    pre=score()
    b.model.train(mode)
    dt=time.monotonic()-start
    step()
    start=time.monotonic()
    mode=b.model.training
    post=score()
    b.model.train(mode)
    for (t,_),a,z in zip(mixed,pre,post,strict=True):
        t.update(gain=z-a,before=a,after=z)
    return dt+time.monotonic()-start
