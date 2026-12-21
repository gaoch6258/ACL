"""Generate one batch of candidate problems per root."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from rsi.core.config import ProposeConfig
from rsi.core.types import Action, Choice, InvalidProposal, Root, Task
from rsi.envs.base import Env
from rsi.policy.policy import Gen, Policy

DECISION_LETTERS = tuple('ABCDEFGH')
_ids = itertools.count()


@dataclass
class Node:
    kind: str                     # root | idea | problem | invalid
    budget: int
    depth: int
    path: list[str]               # ideas from the root down to (and including) this node
    root: Root
    parent: 'Node | None' = None
    text: str = ''
    actions: list[Action] = field(default_factory=list)
    children: list['Node'] = field(default_factory=list)
    forced: bool = False
    task: Task | None = None
    reason: str = ''
    value: float | None = None
    advantage: float = 0.0
    leaf_value: float | None = None
    feedback: str = ''            # observed outcomes of earlier siblings (refine rounds), inherited downwards
    stage: int = 1
    note: str = ''                # plan written by a revision node from the feedback, inherited downwards
    id: int = field(default_factory=lambda: next(_ids))

    def leaves(self):
        if not self.children:
            yield self
        for c in self.children:
            yield from c.leaves()

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def to_json(self) -> dict:
        return dict(id=self.id, kind=self.kind, budget=self.budget, depth=self.depth, text=self.text[:2000], stage=self.stage, note=self.note[:600],
                    forced=self.forced, reason=self.reason, value=self.value, advantage=self.advantage,
                    leaf_value=self.leaf_value, task_key=self.task.key if self.task else None,
                    actions=[dict(tokens=len(a.token_ids), trainable=a.trainable, truncated=a.truncated,
                                  text=a.text[:400]) for a in self.actions],
                    children=[c.to_json() for c in self.children])


class Expander:
    def __init__(self, cfg: ProposeConfig, env: Env, policy: Policy, rng: random.Random):
        self.cfg, self.env, self.policy, self.rng = cfg, env, policy, rng

    # --- prompts -----------------------------------------------------------------------
    def grow(self, frontier):
        gens = []
        for node in frontier:
            choice = node.root.choice
            text = self.policy.render([dict(role='user', content=node.root.instruction)])
            limit = choice.length if choice else self.cfg.problem_max_tokens
            prompt = text + ('Selected letters: ' if choice else '')
            gens.append(Gen(prompt, node.budget, limit, choice, self.cfg.temperature))
        if not gens:
            return
        for node, gen, samples in zip(frontier, gens, self.policy.generate(gens), strict=True):
            for ids, text, trunc in samples:
                action = Action(gen.prompt, ids, text, gen.choice, True, trunc, 'problem')
                child = Node('problem', 1, 1, [], node.root, node, text, [action])
                try:
                    child.task = self.env.compile(node.root, text)
                except InvalidProposal as e:
                    child.kind, child.reason = 'invalid', str(e)
                except Exception as e:
                    child.kind, child.reason = 'invalid', f'error {type(e).__name__}: {e}'[:200]
                node.children.append(child)
