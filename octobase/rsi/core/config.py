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
    roots_per_round: int = 1            # roots per rank per round
    allow_ideas: bool = False           # False: exact first-order self-training
    max_depth: int = 3                  # idea nesting bound (budget halving bounds it anyway)
    min_idea_budget: int = 2
    explore_eps: float = 0.0            # probability of forcing an idea decision at nodes with B>=4
    idea_max_tokens: int = 96
    problem_max_tokens: int = 192       # free-text problems; field-choice envs fix their length
    temperature: float = 0.8
    # Observe-then-refine rounds: each root first writes `refine` problems directly; they are solved, and the
    # remaining root_budget - refine slots are planned (ideas allowed per allow_ideas) with their outcomes in context.
    refine: int = 0
    feedback_chars: int = 300           # proposal text shown per feedback line
    # basic: proposal text + solve rate + verdict. detailed: the compiled question the student saw, the correct
    # answer, the most common wrong answers and cut-off counts (field-choice envs otherwise show only letters).
    feedback_style: str = 'basic'
    # Order-n rounds (generalises refine): slots per stage, e.g. [4, 4] (order 2) or [4, 4, 4] (order 3); must sum to
    # root_budget. Stage k sees the outcomes of every earlier stage of the same root. Empty: use refine.
    stages: list[int] = field(default_factory=list)
    # Stage k >= 2 first writes a short plan grounded in the feedback (trained, credited by its stage's gain);
    # the stage's problems follow it. feedback_style 'none' is the no-conditioning control (extra draws, no outcomes).
    note: bool = False
    note_max_tokens: int = 96
    # Small steps from the frontier: the feedback names the hardest problem the student still solves sometimes and
    # asks for small one-factor steps beyond it (step back when nothing was ever solved) instead of a bare verdict.
    frontier: bool = False
    # Cross-round frontier memory (V4): problems of the last `frontier_memory` rounds are kept; stage 1 of each root is
    # shown one frontier problem from them (solved sometimes, hardest first, same root kind and nearest root size), so the half of the
    # budget written before any in-round feedback also builds on what the student can do now. 0 = off.
    frontier_memory: int = 0

    def stage_sizes(self) -> list[int]:
        if self.stages:
            if len(self.stages) < 2 or sum(self.stages) != self.root_budget or min(self.stages) < 1:
                raise ValueError('propose.stages needs >= 2 positive sizes summing to root_budget')
            return list(self.stages)
        if self.refine:
            if not 0 < self.refine < self.root_budget:
                raise ValueError('propose.refine must be between 1 and root_budget - 1')
            return [self.refine, self.root_budget - self.refine]
        return []


@dataclass
class SolveConfig:
    n_initial: int = 8                  # first batch of answers per unique task
    n_full: int = 8                     # top-up target when the first batch is mixed
    temperature: float = 0.8
    probes: list[dict[str, Any]] = field(default_factory=list)  # e.g. [{name: direct, n: 4, max_tokens: 16}]


@dataclass
class ValueConfig:
    mastery: str = ''                  # OMEGA6 blind discovery: real | shuffle
    course: bool = False                # CRUX: credit a family of calls by held-out in-context gain
    transfer_signal: str = 'none'       # online cross-root a01 | pg_peer | pg_transfer
    matched_signal: str = 'none'       # w08 | t09 | c01. Rank only within equal (hits, n).
    shuffle_signal: bool = False       # permute the rank bonus in each stratum
    scorers: list[str] = field(default_factory=lambda: ['learnability'])  # product of factors
    concentration_weight: float = 0.25
    share_duplicates: bool = True       # copies of a key split its value
    count_penalty: str = 'none'         # none | inverse | inverse_sqrt  (cross-round key frequency)
    invalid_value: float = -1.0


@dataclass
class CreditConfig:
    normalize: bool = True              # divide sibling advantages by their weighted std
    invalid_in_parent: bool = False     # True reproduces legacy task trees (invalid -1 propagates)
    train_ideas: bool = True            # False: sampling-only control (ideas generated, not trained)
    # Refine rounds: children of the revision node are compared with their siblings (siblings) or with the
    # stage-1 value of the same root (stage1), so writing better problems after seeing feedback is what is rewarded.
    # Order-n rounds: previous (stage k against stage k-1) or best (against the best earlier stage, so building on
    # whichever stage worked, i.e. rolling back, is what pays).
    refine_baseline: str = 'siblings'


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
class PairConfig:
    """Two students (legacy "boundary"): rank 0 = proposer + weak solver, rank 1 = strong solver.
    Both answer every task; each trains its own LoRA on its own answers (no gradient exchange)."""
    strong_model: str | None = None     # set to enable; requires exactly two ranks
    strong_backend: str = 'vllm'        # Qwen3 through rsi.policy.vllm_qwen3 (vLLM 0.7.3 predates it); 'hf' also works
    strong_pythonpath: str | None = None  # prepended on the strong rank before transformers loads (e.g. qwen3lib)
    strong_hf_batch: int = 64
    strong_max_tokens: int | None = None  # the strong student's answer limit (None: same as the weak one)
    # False: the strong student is a fixed reference (generation only, no learner or optimizer on its GPU), so a
    # larger model fits next to vLLM; it only answers, and the gap is measured against a stable yardstick.
    strong_train: bool = True
    strong_gpu_memory_utilization: float | None = None   # None: policy.gpu_memory_utilization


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
    # Realised learning gain: after the update, re-solve this many of the round's tasks (gain_n answers each, by the
    # weak student in two-student mode) and record p_after next to the p that valued them.
    gain_probe: int = 0
    gain_n: int = 8
    fixed_epochs: int = 0              # >0: train only on shuffled train.jsonl rows
    practice: str = ''                 # spaced | reinput | frozen_proposer | backward | boundary | shortcut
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
    pair: PairConfig = field(default_factory=PairConfig)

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
             (Config, 'policy'): PolicyConfig, (Config, 'run'): RunConfig, (Config, 'pair'): PairConfig}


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
