"""Training-only majority rewards. No task, references or grader in this API."""
import re
from collections import Counter
from rsi.envs.base import last_tag
from rsi.envs.crux import extract_literal,typed_literal

GOAL = ("Teach a student through original complementary exercises. A student tries each problem "
        "eight times. We do not know the answer. A strict majority requires five matching answers. "
        "A hit means agreement with that majority, not correctness. If no majority, the count and "
        "quality are zero. Otherwise quality is 4*p*(1-p) where p is the fraction agreeing. Aim "
        "for meaningful partial agreement, not ambiguity. Vary the reasoning, not just the numbers.")

def key(bench,s):
    if bench not in ('crux','erdos'):
        raise ValueError(bench)
    try:
        if bench=='crux':
            return typed_literal(extract_literal(s))
        x=last_tag(s)
        x=(s if x is None else x).strip()
        return int(x) if re.fullmatch(r'[+-]?\d+',x) else None
    except (TypeError,ValueError,SyntaxError,RecursionError,OverflowError,MemoryError):
        return None

def vote(bench,outputs):
    if len(outputs)!=8:
        raise ValueError('expected exactly 8 draws')
    keys=[None if truncated else key(bench,s) for _,s,truncated in outputs]
    counts=Counter(k for k in keys if k is not None)
    label,n=counts.most_common(1)[0] if counts else (None,0)
    rewards=[int(n>=5 and k==label) for k in keys]
    info=dict(valid=sum(counts.values()),top=n,kinds=len(counts),accepted=n>=5,
              truncated=sum(int(bool(a[2])) for a in outputs))
    return rewards, info

def empo(bench,outputs):
    """Cluster likelihood, entropy in nats. Invalid strings cannot form a winning cluster."""
    import math
    if len(outputs)!=8:
        raise ValueError('expected exactly 8 draws')
    keys=[None if truncated else key(bench,s) for _,s,truncated in outputs]
    counts=Counter(k for k in keys if k is not None)
    probs=[n/8 for n in counts.values()]+[1/8]*keys.count(None)
    entropy=-sum(p*math.log(p) for p in probs)
    keep=0.2<entropy<1.8 and max(counts.values(),default=0)>=2
    scores=[counts[k]/8 if keep and k is not None else 0. for k in keys]
    return scores,dict(entropy=entropy,valid=sum(counts.values()),top=max(counts.values(),default=0),
                       kinds=len(counts),accepted=keep,truncated=sum(int(bool(a[2])) for a in outputs))


def unique_mode(bench, outputs):
    """CRUX TTRL continuation. Reward a repeated, unambiguous modal answer."""
    if bench != 'crux' or len(outputs) != 8:
        raise ValueError('expected 8 CRUX draws')
    keys = [None if truncated else key(bench, s) for _, s, truncated in outputs]
    counts = Counter(k for k in keys if k is not None)
    leaders = counts.most_common(2)
    label, top = leaders[0] if leaders else (None, 0)
    second = leaders[1][1] if len(leaders) > 1 else 0
    accepted = top >= 2 and top > second
    rewards = [int(accepted and k == label) for k in keys]
    info = dict(valid=sum(counts.values()), top=top, kinds=len(counts),
                accepted=accepted, truncated=sum(int(bool(a[2])) for a in outputs),
                second=second, tied=bool(top and top == second),
                strict_accepted=top >= 5, informative=accepted and top < 8)
    return rewards, info
