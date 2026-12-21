"""Bottom-up credit: V(node) = budget-weighted mean of children; A(child) = V(child) - V(siblings)."""
from __future__ import annotations

import math

from rsi.core.config import CreditConfig
from rsi.core.types import Action
from rsi.propose.tree import Node


def backprop(node: Node, cfg: CreditConfig, invalid_value: float) -> float | None:
    """Fill value/advantage for the subtree; return the node value used by its parent (None: no evidence)."""
    if node.kind == 'problem':
        node.value = node.leaf_value
        return node.value
    if node.kind == 'invalid':
        node.value = invalid_value
        return node.value if cfg.invalid_in_parent else None
    reported = [(c, backprop(c, cfg, invalid_value)) for c in node.children]
    counted = [(c, v) for c, v in reported if v is not None]
    wsum = sum(c.budget for c, _ in counted)
    node.value = sum(c.budget * v for c, v in counted) / wsum if counted else None
    # Sibling advantages. Every child has an own value (invalid children: invalid_value).
    if node.value is not None:
        values = [(c, c.value if c.value is not None else invalid_value) for c in node.children]
        weights = sum(c.budget for c, _ in values)
        var = sum(c.budget * (v - node.value) ** 2 for c, v in values) / max(weights - 1, 1e-9)
        sd = math.sqrt(var) if len(values) > 1 else 0.0
        for c, v in values:
            if sd == 0:
                c.advantage = 0.0
            else:
                c.advantage = (v - node.value) / (sd + 1e-4) if cfg.normalize else v - node.value
    else:
        for c in node.children:
            c.advantage = 0.0
    return node.value


def proposer_samples(tree: Node, cfg: CreditConfig) -> list[tuple[Action, float]]:
    """(action, advantage) for every trainable generation in the tree, zero advantages included."""
    out = []
    for node in tree.walk():
        if node.kind == 'root':
            continue
        for a in node.actions:
            if not a.trainable:
                continue
            if a.kind in ('decision', 'idea') and not cfg.train_ideas:
                continue
            out.append((a, node.advantage))
    return out
