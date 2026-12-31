"""Balanced OMEGA6 training budget."""
from collections import Counter
from rsi.propose.tree import Node

def family_counts(key_counts):
    result = Counter()
    for key, count in key_counts.items():
        result[key.split(':', 1)[0]] += count
    return result


def mixed_roots(env, cfg, rng, key_counts):
    """Budget by actual unique Solver exposures, not by attempted proposals."""
    target, extra = divmod(cfg.run.question_budget, len(env.families))
    if extra:
        raise ValueError('OMEGA6 requires an equal budget for each family')
    counts = family_counts(key_counts)
    pending = [f for f in env.families if counts[f] < target]
    rng.shuffle(pending)
    pending.sort(key=lambda f: counts[f])
    chosen = pending[:cfg.propose.roots_per_round]
    rng.shuffle(chosen)
    return [Node('root', min(cfg.propose.root_budget, target - counts[f]), 0, [],
                 env.family_root(f, rng)) for f in chosen]
