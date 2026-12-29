"""Policy = learner (training copy) + backend (generation copy), kept in sync after every step."""
from __future__ import annotations

import os
from functools import lru_cache
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rsi.core.config import PolicyConfig
from rsi.core.types import Choice
from rsi.policy.backend import Backend, Request, Sample, choice_ids


@dataclass
class Gen:
    """A generation request in text space."""
    prompt: str                 # fully rendered prompt text
    n: int
    max_tokens: int
    choice: Choice | None = None
    temperature: float = 0.8
    greedy: bool = False
    sample_seed: int | None = None


class Policy:
    def __init__(self, cfg: PolicyConfig, *, seed: int, learner=None, backend: Backend | None = None,
                 tokenizer=None, frozen=None):
        self.cfg = cfg
        self.learner = learner
        # frozen: an object with tokenizer, dtype and eos_ids for a generation-only policy (no learner).
        info = learner or frozen
        self.tokenizer = tokenizer or (info.tokenizer if info else None)
        self.backend = backend
        self.version = 0
        self._dir = Path(tempfile.mkdtemp(prefix='rsi-lora-', dir='/dev/shm' if os.path.isdir('/dev/shm') and os.getenv('INA_ERDOS_40G')!='1' else None))
        if backend is None:
            if cfg.backend == 'vllm':
                from rsi.policy.backend import VLLMBackend
                dtype = 'bfloat16' if str(info.dtype).endswith('bfloat16') else 'float16'
                self.backend = VLLMBackend(cfg.model, dtype=dtype, eos_ids=info.eos_ids, lora_rank=cfg.lora_rank,
                                           gpu_memory_utilization=cfg.gpu_memory_utilization,
                                           max_model_len=cfg.max_model_len, enforce_eager=cfg.enforce_eager,
                                           sleep_mode=cfg.sleep_between_phases, seed=seed,
                                           prefix_caching=cfg.prefix_caching)
            elif cfg.backend == 'hf':
                from rsi.policy.backend import HFBackend
                self.backend = HFBackend(learner, cfg.hf_generate_batch)
            else:
                raise ValueError(f'backend {cfg.backend} needs an explicit instance')
        self._choice_cache: dict = {}

    # --- text helpers --------------------------------------------------------------------
    def render(self, prompt) -> str:
        if isinstance(prompt, str):
            return prompt
        return self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)

    @lru_cache(maxsize=1024)
    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def allowed(self, choice: Choice) -> list[int]:
        if choice not in self._choice_cache:
            self._choice_cache[choice] = choice_ids(self.tokenizer, choice)
        return self._choice_cache[choice]

    # --- generation ----------------------------------------------------------------------
    def generate(self, gens: Sequence[Gen]) -> list[list[tuple[list[int], str, bool]]]:
        reqs = []
        for g in gens:
            r = Request(self.encode(g.prompt), g.n, g.max_tokens, g.temperature, greedy=g.greedy,
                        sample_seed=g.sample_seed)
            if g.choice is not None:
                r.allowed_ids, r.fixed_length = self.allowed(g.choice), g.choice.length
            if getattr(self,"use_answer_stop",False) and g.prompt.endswith("<answer>\n(1)"):
                r.answer_stop=True
            import knights_k2 as k2
            names = k2.roster(g.prompt)
            if names:
                assert not g.choice and len(names) <= g.max_tokens
                r.role_k2 = True
                r.allowed_ids = k2.allowed(self.tokenizer, g.prompt)
                r.fixed_length = len(names)
            reqs.append(r)
        out = self.backend.generate(reqs) if reqs else []
        if any(r.role_k2 for r in reqs):
            print('K2_ROLES', k2.audit(self.tokenizer, [g.prompt for g in gens],
                [[{'ids': s.token_ids} for s in group] for group in out]), flush=True)
        return [[(s.token_ids, k2.render(g.prompt, s.token_ids, self.tokenizer), False)
                 if r.role_k2 else (s.token_ids, self.decode(s.token_ids), s.truncated)
                 for s in samples] for g, r, samples in zip(gens, reqs, out, strict=True)]

    # --- synchronisation -----------------------------------------------------------------
    def sync(self):
        """Publish the learner's current adapter to the generation backend."""
        self.version += 1
        if self.learner is None:
            self.backend.load_adapter(None, self.version)
            return
        path = self._dir / f'v{self.version}'
        self.learner.save_adapter(path)
        self.backend.load_adapter(str(path), self.version)
        for old in self._dir.glob('v*'):
            if old != path and int(old.name[1:]) < self.version - 1:
                shutil.rmtree(old, ignore_errors=True)

    def close(self):
        shutil.rmtree(self._dir, ignore_errors=True)


class FieldPolicy(Policy):
    def render(self, prompt):
        # Preserve the Knights benchmark's custom reasoning and answer prefills.
        if isinstance(prompt,str):
            return prompt
        return self.tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True,
                                                   enable_thinking=False)
