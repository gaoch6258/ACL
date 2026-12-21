"""Data passed between stages. Plain dataclasses so every round can be logged as JSON."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable


class InvalidProposal(ValueError):
    """The environment rejected a proposal. The message is logged as the reason."""


@dataclass(frozen=True)
class Choice:
    """A restricted action: one token per position, each from `options` (single-token strings)."""
    options: tuple[str, ...]
    length: int = 1


@dataclass
class Root:
    """A procedural specification the proposer instantiates."""
    instruction: str                     # what to propose, shown at every depth
    choice: Choice | None = None         # field-choice proposal format; None means free text
    seed: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Task:
    """A compiled, verified problem."""
    question: str                        # solver-facing question body (no chat template)
    gold: Any
    key: str                             # computation key for deduplication
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Grade:
    reward: float                        # training reward for the solver group
    correct: bool                        # strict correctness
    answer_key: Hashable | None = None   # canonical final answer, None if unparseable
    truncated: bool = False


@dataclass
class Action:
    """One generation call whose tokens receive one advantage."""
    prompt: str
    token_ids: list[int]
    text: str
    choice: Choice | None = None         # restricted softmax for training if set
    trainable: bool = True               # forced decisions are not trained
    truncated: bool = False
    kind: str = 'problem'                # decision | idea | problem | answer


@dataclass
class Answer:
    token_ids: list[int]
    text: str
    grade: Grade | None = None
    probe: str = 'policy'                # which answer distribution produced it


@dataclass
class TaskResult:
    """All answers to one unique task, with derived statistics."""
    task: Task
    prompt: str
    answers: list[Answer]
    probes: dict[str, list[Answer]] = field(default_factory=dict)
    stats: dict[str, float] = field(default_factory=dict)
    value: float = 0.0

    @property
    def n(self) -> int:
        return len(self.answers)

    @property
    def hits(self) -> int:
        return sum(a.grade.correct for a in self.answers)
