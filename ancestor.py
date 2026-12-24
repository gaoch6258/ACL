"""A single restricted token selects a shared ancestor. Only finished windows enter storage."""
import json, os, random
from statistics import fmean
from rsi.core.types import Choice
from rsi.policy.policy import Gen
from rsi.policy.learner import TrainSample


def variant():
    v = os.environ["INA_ANCESTOR"]
    if v not in ("learned", "random"):
        raise ValueError(v)
    return v


def remember(memory, new, r):
    if r == 1:
        memory.archive = {}
    recent = {}
    for t in new:
        key = t["key"]
        rec = memory.archive.setdefault(key, dict(obj=t["obj"], first=r, count=0))
        rec.update(last=r, hits=t["hits"], count=rec["count"]+1)
        if t["depth"] == 2:
            recent[key] = None
    memory.recent = list(recent)
    memory.last_round = r


def choose(policy, select, memory, r, band):
    # Match the original previous-round root size. Two recent offspring and
    # two historical problems of that same size. No selection on test results.
    assert memory.last_round == r-1
    archive = memory.archive
    rng = random.Random(f"ancestor-menu-17-{r}")
    picked = rng.sample(memory.recent, min(2, len(memory.recent)))
    size = len(archive[picked[0]]["obj"])
    past = [k for k,v in archive.items() if len(v["obj"]) == size and k not in picked]
    older = [k for k in past if archive[k]["last"] < r-1]
    picked.extend(rng.sample(older,min(2,len(older))))
    rest = [k for k in past if k not in picked]
    picked.extend(rng.sample(rest,min(4-len(picked),len(rest))))
    rng.shuffle(picked)
    candidates = [dict(key=k, **archive[k]) for k in picked]
    assert all(t["last"]<r and len(t["obj"])==size for t in candidates)
    chooser = (r-2)%3
    labels = "ABCD"[:len(picked)]
    prompt = (f"Choose one parent puzzle for three agents to develop into new puzzles with {band} speakers. "
              "Each statement belongs to its speaker in order. Positive index means knight, negative means knave. "
              "Select logic that can inspire diverse descendants with a unique solution. Aim for about 4 of 8 "
              "correct attempts on the descendants, maximizing 4p(1-p). An easy parent can still be useful. "
              "The number in parentheses is the last correct count out of 8 on the parent.\n")
    prompt += "\n".join(f"{a} ({t['hits']}/8) "+json.dumps(t['obj'],separators=(',',':'))
                        for a,t in zip(labels,candidates))
    prompt = policy.render([dict(role="user",content=prompt+"\nReturn one letter.")])+"Choice: "
    pid = policy.encode(prompt)
    assert len(pid)+1<=4096
    # Same forward pass and RNG call count in both arms. Control never trains this token.
    select(chooser)
    opts = Choice(tuple(labels),1)
    allowed = policy.allowed(opts)
    [[(ids,_,_)]] = policy.generate([Gen(prompt,1,1,choice=opts)])
    assert len(ids)==1 and ids[0] in allowed
    sampled = allowed.index(ids[0])
    reference = rng.randrange(len(picked))
    uniform = rng.randrange(len(picked))
    action = sampled if variant()=="learned" else uniform
    slot = rng.randrange(2)
    indices = [reference, reference]
    indices[slot] = action
    record = dict(arm=variant(),agent=chooser,slot=slot,menu=candidates,model=sampled,
                  chosen=action,reference=reference,collision=action==reference,archive_before=len(archive))
    return [candidates[k]["obj"] for k in indices],record,(pid,ids,allowed)


def finish(record, token, recs, samples):
    values = []
    for j in range(2):
        levels = []
        for depth in (1,2):
            q = [x["q"] for b in recs if b["j"]==j and b["depth"]==depth for x in b["items"]]
            assert len(q)==12
            levels.append(fmean(q))
        values.append(levels)
    j = record["slot"]
    delta = fmean(values[j])-fmean(values[1-j])
    applied = delta if record["arm"]=="learned" and len(record["menu"])>1 else 0.
    record.update(values=values,delta=delta,applied=applied)
    if applied:
        # Reserve the weight of one typical first-generation item, keeping
        # answer:problem at 1:1. No new head, role normalization or optimizer step.
        group = samples[record["agent"]]
        weight = .25/8
        for s in group:
            if s.role=="problem":
                s.weight *= (1-2*weight)
        pid,ids,allowed = token
        group.append(TrainSample(pid,ids,applied,weight,allowed,"problem"))


def validate(z, arm):
    r=z["round"]
    a=z["ancestry"]
    assert z["archive_size"]>0
    if r==1:
        assert a is None
        return
    assert a["arm"]==arm and a["agent"]==(r-2)%3
    assert 1<=len(a["menu"])<=4 and all(t["last"]<r for t in a["menu"])
    if arm=="learned":assert a["chosen"]==a["model"]
    j=a["slot"]
    for slot,k in ((j,a["chosen"]),(1-j,a["reference"])):
        assert all(g[slot]["key"]==a["menu"][k]["key"] for g in z["roots"])
        for d in (1,2):
            q=[x["hits"]*(8-x["hits"])/16 for g in z["sets"] if g["slot"]==slot and g["depth"]==d for x in g["items"]]
            assert len(q)==12 and fmean(q)==a["values"][slot][d-1]
    assert a["delta"]==fmean(a["values"][j])-fmean(a["values"][1-j])
    assert a["applied"]==(a["delta"] if arm=="learned" and len(a["menu"])>1 else 0.)
