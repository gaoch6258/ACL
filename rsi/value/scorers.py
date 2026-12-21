"""Learning signal multiplied by direct-answer miss rate."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable

from rsi.core.config import ValueConfig
from rsi.core.types import TaskResult


def statistics(r: TaskResult) -> dict:
    n = r.n
    p = r.hits / n if n else 0.0
    wrong = [a.grade.answer_key for a in r.answers if not a.grade.correct]
    keys = Counter(k for k in wrong if k is not None)
    top = keys.most_common(1)[0][1] if keys else 0
    s = dict(n=n, hits=r.hits, p=p, truncated=sum(a.grade.truncated for a in r.answers),
             wrong=len(wrong), unparsed=sum(k is None for k in wrong),
             concentration=top / len(wrong) if wrong and top >= 2 else 0.0)
    for name, answers in r.probes.items():
        s[f'p_{name}'] = sum(a.grade.correct for a in answers) / len(answers) if answers else 0.0
        s[f'n_{name}'] = len(answers)
        s[f'truncated_{name}'] = sum(a.grade.truncated for a in answers)
        s[f'unparsed_{name}'] = sum(a.grade.answer_key is None for a in answers)
    return s


FACTORS: dict[str, Callable[[dict, ValueConfig], float]] = {
    'learnability': lambda s, c: 4 * s['p'] * (1 - s['p']),
    'direct_miss': lambda s, c: 1 - s['p_direct'] if 0 < s['p'] < 1 else 0.,
}


def score_stats(stats: dict, cfg: ValueConfig) -> float:
    """Product of the configured factors; records each factor in stats as f_<name>."""
    value = 1.0
    for name in cfg.scorers:
        f = FACTORS[name](stats, cfg)
        stats[f'f_{name}'] = f
        value *= f
    return value


def score(r: TaskResult, cfg: ValueConfig) -> float:
    r.stats = statistics(r)
    r.value = score_stats(r.stats, cfg)
    return r.value


def count_penalty(kind: str, previous: int) -> float:
    if kind == 'none' or previous == 0:
        return 1.0
    if kind == 'inverse':
        return 1.0 / (1 + previous)
    if kind == 'inverse_sqrt':
        return (1 + previous) ** -0.5
    raise ValueError(kind)
