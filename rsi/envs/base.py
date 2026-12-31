"""Environment interface. An environment owns every bench-specific detail."""
from __future__ import annotations

import json
import random
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Sequence

from rsi.core.types import Choice, Grade, InvalidProposal, Root, Task

LETTERS = ('A', 'B', 'C', 'D')
Prompt = str | list  # raw text, or chat messages to be templated by the policy


class Env(ABC):
    name: str = ''
    solver_max_tokens: int = 1024
    holdout_splits: tuple[str, ...] = ('test',)

    def __init__(self, family: str | None = None, data_dir: str | None = None, **options):
        self.family = family
        self.data_dir = Path(data_dir) if data_dir else None
        self.options = options

    # --- proposing -------------------------------------------------------------------
    @abstractmethod
    def root(self, rng: random.Random) -> Root:
        """A procedural specification. Must not read bench training or test rows."""

    @abstractmethod
    def compile(self, root: Root, text: str) -> Task:
        """Turn the proposer's problem text into a verified task, or raise InvalidProposal."""

    # --- solving ---------------------------------------------------------------------
    @abstractmethod
    def solver_prompt(self, task: Task) -> Prompt:
        ...

    @abstractmethod
    def grade(self, task: Task, response: str) -> Grade:
        ...

    def probe_prompt(self, task: Task, probe: str) -> Prompt:
        """Alternative answer distributions used by scorers. 'direct' answers without reasoning."""
        if probe != 'direct':
            raise ValueError(f'unknown probe {probe}')
        return [dict(role='user', content=self.direct_question(task))]

    def grade_probe(self, task: Task, response: str, probe: str) -> Grade:
        return self.grade(task, response)

    def direct_question(self, task: Task) -> str:
        return (task.question + '\n\nDo not explain or show any work. '
                'Reply immediately with only the final answer in the required format.')

    # --- held-out --------------------------------------------------------------------
    def holdout(self, split: str) -> list[Task]:
        if self.data_dir is None:
            raise ValueError(f'{self.name}: no data_dir for held-out split {split}')
        rows = [json.loads(l) for l in (self.data_dir / f'{split}.jsonl').read_text().splitlines()]
        return [self.holdout_task(r) for r in rows]

    def holdout_task(self, row: dict) -> Task:
        gold = row['gold']
        return Task(question=row['question'], gold=gold, key=row['id'], meta=dict(id=row['id']))


# --- helpers shared by environments -----------------------------------------------------

def payload(text: str) -> Any:
    """Parse a JSON proposal, tolerating a single code fence, text after the JSON value, and a one-key object
    wrapping it ({"matrix": [...]}), so that format slips do not dominate early rounds."""
    s = text.strip()
    m = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', s, re.S) or re.match(r'```(?:json)?\s*(.*?)\s*```', s, re.S)
    if m:
        s = m.group(1)
    try:
        value = json.loads(s)
    except json.JSONDecodeError as e:
        start = min((i for i in (s.find('['), s.find('{')) if i >= 0), default=-1)
        try:
            value = json.JSONDecoder().raw_decode(s[start:])[0] if start >= 0 else None
        except json.JSONDecodeError:
            value = None
        if value is None:
            raise InvalidProposal(f'json: {e.msg}') from None
    if isinstance(value, dict) and len(value) == 1 and isinstance(next(iter(value.values())), list):
        value = next(iter(value.values()))
    return value


def integer(x: Any, lo: int, hi: int) -> int:
    if type(x) is not int or not lo <= x <= hi:
        raise InvalidProposal(f'integer out of range [{lo},{hi}]')
    return x


def field_root(description: str, fields: Sequence[tuple[str, Sequence[Any]]], seed: int,
               **meta) -> Root:
    """A proposal made of one letter per field. Format errors are impossible by construction."""
    rows = [f'{label}: ' + ', '.join(f'{c}={v}' for c, v in zip(LETTERS, opts)) for label, opts in fields]
    text = (description + ' Choose one letter A, B, C, or D for each row, in order.\n' + '\n'.join(rows))
    return Root(instruction=text, choice=Choice(LETTERS, len(fields)), seed=seed,
                meta=dict(meta, fields=[list(map(_jsonable, opts)) for _, opts in fields]))


def decode_fields(root: Root, text: str) -> list[Any]:
    letters = text.strip()
    fields = root.meta['fields']
    if len(letters) != len(fields) or any(c not in LETTERS for c in letters):
        raise InvalidProposal('field letters')
    return [opts[LETTERS.index(c)] for opts, c in zip(fields, letters)]


def _jsonable(v):
    return v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else repr(v)


def last_boxed_int(text: str) -> int | None:
    hits = re.findall(r'\\boxed\{\s*([+-]?\d[\d,]*)\s*\}', text)
    return int(hits[-1].replace(',', '')) if hits else None


def last_tag(text: str, tag: str = 'answer') -> str | None:
    hits = re.findall(rf'<{tag}>(.*?)</{tag}>', text, re.S)
    return hits[-1].strip() if hits else None


REGISTRY: dict[str, Callable[..., Env]] = {}


def register(name: str):
    def wrap(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return wrap


def make_env(name: str, family: str | None = None, data_dir: str | None = None, **options) -> Env:
    import rsi.envs  # noqa: F401  (populates the registry)
    return REGISTRY[name](family=family, data_dir=data_dir, **options)
