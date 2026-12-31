"""Typed run configuration. Every experiment is one YAML/JSON file of these fields."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EnvConfig:
    name: str = 'omega'                 # registry key, e.g. omega, crux, erdos, knights
    family: str | None = None           # e.g. gcd / polygon / linear for omega
    data_dir: str | None = None         # held-out files; training never reads bench rows
    solver_max_tokens: int | None = None  # None: the environment default
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProposeConfig:
    root_budget: int = 8                # leaves per root (B)
    roots_per_round: int = 1            # global roots per round
    allow_ideas: bool = False           # False: exact first-order self-training
    problem_max_tokens: int = 192       # free-text problems; field-choice envs fix their length
    temperature: float = 0.8


@dataclass
class SolveConfig:
    n_initial: int = 8                  # first batch of answers per unique task
    n_full: int = 8                     # top-up target when the first batch is mixed
    temperature: float = 0.8
    probes: list[dict[str, Any]] = field(default_factory=list)  # e.g. [{name: direct, n: 4, max_tokens: 16}]


@dataclass
class ValueConfig:
    scorers: list[str] = field(default_factory=lambda: ['learnability'])  # product of factors
    share_duplicates: bool = True       # copies of a key split its value
    count_penalty: str = 'none'         # none | inverse | inverse_sqrt  (cross-round key frequency)
    invalid_value: float = -1.0


@dataclass
class CreditConfig:
    normalize: bool = True              # divide sibling advantages by their weighted std
    invalid_in_parent: bool = False     # True reproduces legacy task trees (invalid -1 propagates)
    train_ideas: bool = True            # False: sampling-only control (ideas generated, not trained)


@dataclass
class PolicyConfig:
    model: str = '/model'
    dtype: str = 'auto'                 # auto: bf16 if supported else fp16
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_targets: list[str] = field(default_factory=lambda: ['q_proj', 'k_proj', 'v_proj', 'o_proj'])
    lr: float = 1e-5
    kl_coef: float = 0.001
    grad_clip: float = 1.0
    proposer_weight: float = 0.5
    solver_weight: float = 0.5
    updates_per_round: int = 1          # sequential optimizer steps per generation round (trees split round-robin)
    role_balance: bool = True           # combine per-role unit-norm gradients weighted by each role's loss weight
    train_token_budget: int = 16384     # tokens per training micro-batch (padded)
    gradient_checkpointing: bool = True
    backend: str = 'vllm'               # vllm | hf | fake
    gpu_memory_utilization: float = 0.35
    max_model_len: int = 4096
    prefix_caching: bool | None = None  # None = on for compute capability >= 8 (V100 prefix-prefill kernel crashes)
    enforce_eager: bool = False
    sleep_between_phases: bool = False  # vLLM sleep mode while training (frees KV + weights)
    hf_generate_batch: int = 32


@dataclass
class RunConfig:
    seed: int = 17
    question_budget: int = 5000         # unique solver task groups, the comparison denominator
    max_rounds: int | None = None
    save_every: int = 10
    keep_checkpoints: int = 2
    eval_every_questions: int = 1000
    eval_splits: list[str] = field(default_factory=list)
    eval_limit: int = 0                 # >0: evaluate only the first eval_limit items of each split (probes)
    archive_evals: bool = False         # retain evaluated adapters and answer text


@dataclass
class Config:
    name: str = 'run'
    env: EnvConfig = field(default_factory=EnvConfig)
    propose: ProposeConfig = field(default_factory=ProposeConfig)
    solve: SolveConfig = field(default_factory=SolveConfig)
    value: ValueConfig = field(default_factory=ValueConfig)
    credit: CreditConfig = field(default_factory=CreditConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, data: dict):
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f'unknown {cls.__name__} fields: {sorted(unknown)}')
    kwargs = {}
    for name, value in data.items():
        sub = _SECTIONS.get((cls, name))
        kwargs[name] = _build(sub, value or {}) if sub else value
    return cls(**kwargs)


_SECTIONS = {(Config, 'env'): EnvConfig, (Config, 'propose'): ProposeConfig, (Config, 'solve'): SolveConfig,
             (Config, 'value'): ValueConfig, (Config, 'credit'): CreditConfig,
             (Config, 'policy'): PolicyConfig, (Config, 'run'): RunConfig}


def from_dict(data: dict) -> Config:
    return _build(Config, data)


def load(path: str | Path, overrides: list[str] = ()) -> Config:
    """Read YAML or JSON, then apply dotted overrides such as policy.lr=2e-5."""
    text = Path(path).read_text()
    if str(path).endswith(('.yaml', '.yml')):
        import yaml
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    for item in overrides:
        key, raw = item.split('=', 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = data
        *parents, leaf = key.split('.')
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return from_dict(data)
