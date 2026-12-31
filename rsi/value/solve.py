"""Answer matrix for unique tasks: adaptive policy answers plus optional untrained probes."""
from __future__ import annotations

from rsi.core.config import SolveConfig
from rsi.core.types import Answer, Task, TaskResult
from rsi.envs.base import Env
from rsi.policy.policy import Gen, Policy


def solve(tasks: list[Task], env: Env, policy: Policy, cfg: SolveConfig, max_tokens: int,
          *, seed_start=None) -> list[TaskResult]:
    prompts = [policy.render(env.solver_prompt(t)) for t in tasks]
    results = [TaskResult(t, p, []) for t, p in zip(tasks, prompts)]
    _answer(results, env, policy, [cfg.n_initial] * len(tasks), max_tokens, cfg.temperature, seed_start)
    if cfg.n_full > cfg.n_initial:
        top = [cfg.n_full - cfg.n_initial if 0 < r.hits < r.n else 0 for r in results]
        _answer(results, env, policy, top, max_tokens, cfg.temperature)
    for index, probe in enumerate(cfg.probes):
        name, n = probe['name'], probe.get('n', 4)
        selected = [r for r in results if not probe.get('mixed_only') or 0 < r.hits < r.n]
        if not selected:
            continue
        gens = [Gen(policy.render(env.probe_prompt(r.task, name)), n, probe.get('max_tokens', 32), None,
                    probe.get('temperature', cfg.temperature)) for r in selected]
        # vLLM seeds requests by call number. Keep probes off the main sampling stream.
        calls = getattr(policy.backend, 'calls', None) if probe.get('separate_rng') else None
        try:
            if calls is not None:
                policy.backend.calls = calls + (index + 1) * 100_000_000
            outputs = policy.generate(gens)
        finally:
            if calls is not None:
                policy.backend.calls = calls
        for r, samples in zip(selected, outputs, strict=True):
            r.probes[name] = []
            for ids, text, trunc in samples:
                grade = env.grade_probe(r.task, text, name)
                grade.truncated = trunc
                r.probes[name].append(Answer(ids, text, grade, name))
    return results


def _answer(results, env, policy, counts, max_tokens, temperature, seed_start=None):
    idx = [i for i, n in enumerate(counts) if n > 0]
    outs = policy.generate([Gen(results[i].prompt, counts[i], max_tokens, None, temperature,
                                sample_seed=None if seed_start is None else seed_start + i) for i in idx])
    for i, samples in zip(idx, outs):
        for ids, text, trunc in samples:
            g = env.grade(results[i].task, text)
            g.truncated = trunc
            results[i].answers.append(Answer(ids, text, g))
