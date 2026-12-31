"""Generation backends. All return token ids so training sees exactly the sampled tokens."""
from __future__ import annotations

import os
U = 8 if os.environ.get("INA_24GB")=="1" else 24
import random
from dataclasses import dataclass
from typing import Callable, Sequence

from rsi.core.types import Choice


@dataclass
class Request:
    prompt_ids: list[int]
    n: int
    max_tokens: int
    temperature: float = 0.8
    allowed_ids: list[int] | None = None   # restricted choice: every position from this set
    fixed_length: int | None = None        # restricted choice length
    greedy: bool = False
    sample_seed: int | None = None
    answer_stop: bool = False


@dataclass
class Sample:
    token_ids: list[int]
    truncated: bool


def bounded_rollout(engine, prompts, params, lora, counter, check):
    """Reserve all n children before admission, including not-yet-prefilled groups.
    Release credit only on a confirmed finish. Never change n or split an RNG stream.
    """
    assert len(prompts) == len(params) and not engine.has_unfinished_requests()
    results = [None] * len(params)
    live = {}
    i = 0
    used = peak = refills = 0
    while i < len(params) or live:
        while i < len(params) and used + params[i].n <= U:
            name = str(next(counter))
            n = params[i].n
            assert 1 <= n <= U and name not in live
            engine.add_request(name, prompts[i], params[i], lora_request=lora)
            live[name] = (i, n)
            used += n
            peak = max(peak, used)
            i += 1
        if not live or not engine.has_unfinished_requests():
            raise RuntimeError("rollout lost pending requests")
        for out in engine.step():
            j, old = live[out.request_id]
            if out.finished:
                assert len(out.outputs) == params[j].n
                results[j] = out
                used -= old
                del live[out.request_id]
            elif i < len(params):
                # Cumulative output can be partial during prefill.
                done = sum(c.finish_reason is not None for c in out.outputs)
                now = params[j].n - done
                assert 0 <= now <= old
                used -= old - now
                live[out.request_id] = (j, now)
        assert 0 <= used <= U
        if i < len(params) and used + params[i].n <= U:
            refills += int(used > 0)
            check()
    check()
    assert not engine.has_unfinished_requests() and used == 0 and all(x is not None for x in results)
    return results, peak, refills


class Backend:
    def generate(self, requests: Sequence[Request]) -> list[list[Sample]]:
        raise NotImplementedError

    def load_adapter(self, path: str | None, version: int) -> None:
        """Make subsequent generations use the LoRA adapter saved at path (None: base model)."""

    def sleep(self) -> None:
        ...

    def wake(self) -> None:
        ...


class VLLMBackend(Backend):
    def __init__(self, model: str, *, dtype: str, eos_ids: list[int], lora_rank: int, gpu_memory_utilization: float,
                 max_model_len: int, enforce_eager: bool, sleep_mode: bool, seed: int,
                 prefix_caching: bool | None = None):
        from vllm import LLM
        if prefix_caching is None:
            import torch
            prefix_caching = torch.cuda.get_device_capability()[0] >= 8
        self.native = os.getenv("INA_NATIVE") == "1"
        extra = {}
        if self.native:
            assert not prefix_caching and max_model_len == 4096 and dtype=="bfloat16"
            extra.update(max_num_seqs=U, tensor_parallel_size=1)
            if os.getenv("INA_ERDOS_40G")=="1":
                # Reserve 6400 blocks (14.0625 GiB), more than 24 full contexts.
                # Limit excess KV allocation so the co-resident learner has workspace.
                extra.update(block_size=16,num_gpu_blocks_override=2112 if U==8 else 6400)
        self.llm = LLM(model=model, dtype=dtype, enable_lora=True, max_lora_rank=lora_rank, max_loras=int(os.getenv("RSI_MAX_LORAS","1")),
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                       enforce_eager=enforce_eager, enable_sleep_mode=sleep_mode, seed=seed,
                       enable_prefix_caching=prefix_caching, **extra)
        if self.native:
            engine=self.llm.llm_engine
            cfg=engine.cache_config
            sched=engine.scheduler_config
            self.scheduler,=engine.scheduler
            assert sched.max_num_seqs==U and not cfg.enable_prefix_caching
            assert engine.model_config.hf_config.model_type=="qwen3"
            blocks=cfg.num_gpu_blocks
            required=U*((max_model_len+cfg.block_size-1)//cfg.block_size+1)
            self.capacity=dict(blocks=blocks,required=required,block_size=cfg.block_size,
                               max_num_seqs=sched.max_num_seqs,max_model_len=max_model_len,
                               max_num_batched_tokens=sched.max_num_batched_tokens,prefix=False)
            print("INA_KV",self.capacity,flush=True)
            if blocks*.98<required:
                raise RuntimeError("insufficient KV capacity for all full sequences")
            self.check_preemption()
        self.eos_ids = eos_ids
        self.lora = None
        self.seed = seed
        self.calls = 0
        # Only token ids and finish reasons are consumed. Policy.decode handles
        # text once, after generation. Direct has no textual stop conditions.
        self.token_only = os.getenv("RSI_TOKEN_ONLY") == "1"
        self.omega_stream = False
        self.stream_stats = []

    def check_preemption(self):
        if self.scheduler.num_cumulative_preemption != 0:
            raise RuntimeError("KV preemption detected, stopping before optimizer/eval commit")
        return 0

    def load_adapter(self, path, version):
        from vllm.lora.request import LoRARequest
        self.lora = LoRARequest(f'policy-{version}', version + 1, path) if path else None

    def generate(self, requests):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        self.calls += 1
        stream = self.native and self.omega_stream and requests and all(
            r.n == 8 and r.max_tokens == getattr(self,"stream_tokens",2048) and not r.greedy and r.allowed_ids is None
            for r in requests)
        # The C matrices are still three logical calls of 16, each with its original seeds.
        combined = stream and len(requests) == 48
        prompts, params = [], []
        owners, physical = [], []
        for i, r in enumerate(requests):
            if combined and i in (16, 32):
                self.calls += 1
            index = i % 16 if combined else i
            kw = dict(n=r.n, max_tokens=r.max_tokens, stop_token_ids=self.eos_ids, skip_special_tokens=False,
                      seed=r.sample_seed if r.sample_seed is not None else hash((self.seed, self.calls, index)) & 0x7fffffff)
            if r.answer_stop:
                kw.update(stop=["</answer>"],include_stop_str_in_output=True)
            elif self.token_only:
                kw['detokenize'] = False
            if r.greedy:
                kw.update(temperature=0.0)
            else:
                kw.update(temperature=r.temperature, top_p=1.0, top_k=-1)
            if r.allowed_ids is not None:
                kw.update(allowed_token_ids=r.allowed_ids, min_tokens=r.fixed_length, max_tokens=r.fixed_length)
            count = kw["n"]
            if count>U:
                assert U==8 and not stream and count==16 and r.allowed_ids is not None and not r.greedy
            for offset in range(0,count,U):
                from dataclasses import replace
                n=min(count-offset,U)
                seed=kw["seed"] if not offset else (kw["seed"] ^ 0x40000000)
                prompts.append(TokensPrompt(prompt_token_ids=r.prompt_ids))
                params.append(SamplingParams(**dict(kw,n=n,seed=seed)))
                physical.append(r if count==n else replace(r,n=n))
                owners.append(i)
        if self.native:
            self.check_preemption()
            spans = native_spans(physical)
        else:
            spans = [(0,len(prompts))]
        outs=[]
        if stream:
            import time
            from vllm.sampling_params import RequestOutputKind
            assert self.token_only and len(requests) in (12,48)
            start_time = time.monotonic()
            for p in params:
                p.output_kind = RequestOutputKind.CUMULATIVE
            outs, peak, refills = bounded_rollout(self.llm.llm_engine, prompts, params,
                self.lora, self.llm.request_counter, self.check_preemption)
            self.stream_stats.append(dict(groups=len(outs), peak=peak, refills=refills,
                tokens=sum(len(c.token_ids) for x in outs for c in x.outputs),
                sec=time.monotonic()-start_time))
            spans = []
        for start,end in spans:
            outs.extend(self.llm.generate(prompts[start:end], params[start:end], lora_request=self.lora, use_tqdm=False))
            if self.native:
                self.check_preemption()
        assert len(outs)==len(physical)
        merged=[[] for _ in requests]
        for i,o in zip(owners,outs,strict=True):
            merged[i].extend(Sample(list(c.token_ids),c.finish_reason=='length') for c in o.outputs)
        assert all(len(g)==r.n for g,r in zip(merged,requests,strict=True))
        return merged

    def sleep(self):
        self.llm.sleep(level=1)

    def wake(self):
        import gc
        import torch
        import time
        # Keep automatic GC. Only force a whole-heap sweep periodically on long runs.
        interval = max(1, int(os.getenv("RSI_FULL_GC_EVERY", "1")))
        self._wakes = getattr(self, "_wakes", 0) + 1
        full = self._wakes % interval == 0
        t = time.perf_counter()
        gc.collect(2 if full else 0)
        cleared = time.perf_counter()
        torch.cuda.empty_cache()   # hand the learner's cached activations back before vLLM remaps its pool
        released = time.perf_counter()
        self.llm.wake_up()
        self.wake_stats = dict(full_gc=full, gc_s=round(cleared-t, 4),
                               empty_cache_s=round(released-cleared, 4),
                               wake_s=round(time.perf_counter()-released, 4))


class HFBackend(Backend):
    """Batched transformers generation sharing the learner's model (V100 fallback)."""

    def __init__(self, learner, batch: int):
        self.learner = learner
        self.batch = batch

    def generate(self, requests):
        import torch
        model, tok = self.learner.model, self.learner.tokenizer
        flat = [(i, r) for i, r in enumerate(requests) for _ in range(r.n)]
        results: list[list[Sample]] = [[] for _ in requests]
        # Group identical settings so one generate call serves many prompts.
        keyf = lambda x: (x[1].max_tokens if x[1].fixed_length is None else x[1].fixed_length,
                          x[1].greedy, tuple(x[1].allowed_ids or ()), x[1].temperature)
        model.eval()
        with torch.no_grad():
            groups: dict = {}
            for item in flat:
                groups.setdefault(keyf(item), []).append(item)
            for (limit, greedy, allowed, temp), items in groups.items():
                items.sort(key=lambda x: len(x[1].prompt_ids))
                for s in range(0, len(items), self.batch):
                    chunk = items[s:s + self.batch]
                    width = max(len(r.prompt_ids) for _, r in chunk)
                    pad = tok.pad_token_id
                    ids = torch.tensor([[pad] * (width - len(r.prompt_ids)) + r.prompt_ids for _, r in chunk], device='cuda')
                    mask = torch.tensor([[0] * (width - len(r.prompt_ids)) + [1] * len(r.prompt_ids) for _, r in chunk], device='cuda')
                    processors = []
                    if allowed:
                        allowed_t = torch.tensor(allowed, device='cuda')

                        def restrict(_, scores, allowed_t=allowed_t):
                            out = torch.full_like(scores, -torch.inf)
                            out[:, allowed_t] = scores[:, allowed_t]
                            return out
                        processors.append(restrict)
                    y = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=limit,
                                       min_new_tokens=limit if allowed else 0, do_sample=not greedy,
                                       temperature=None if greedy else temp, top_k=0 if not greedy else None, top_p=1.0,
                                       pad_token_id=pad, eos_token_id=self.learner.eos_ids, logits_processor=processors)
                    for (i, _), row in zip(chunk, y[:, width:].tolist()):
                        out, done = [], False
                        for t in row:
                            out.append(t)
                            if t in self.learner.eos_ids:
                                done = True
                                break
                        results[i].append(Sample(out, not done and not allowed))
        return results


class FakeBackend(Backend):
    """Deterministic scripted generation for tests: `script(prompt_ids, request, rng) -> token ids`."""

    def __init__(self, script: Callable, seed: int = 0):
        self.script = script
        self.rng = random.Random(seed)
        self.version = 0

    def load_adapter(self, path, version):
        self.version = version

    def generate(self, requests):
        return [[Sample(*self.script(r, self.rng)) for _ in range(r.n)] for r in requests]


def choice_ids(tokenizer, choice: Choice) -> list[int]:
    ids = []
    for opt in choice.options:
        enc = tokenizer.encode(opt, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f'choice option {opt!r} is not a single token')
        ids.append(enc[0])
    return ids

def native_spans(requests):
    """V0 forks n-way prompts. Keep the expanded training batch within U24.
    Greedy evaluation retains the original single continuous scheduler queue."""
    start=count=0
    spans=[]
    greedy=all(r.greedy and r.n==1 for r in requests)
    for i,r in enumerate(requests):
        if not 0<r.n<=U or len(r.prompt_ids)+r.max_tokens>4096:
            raise ValueError("request exceeds native concurrency or context")
        if not greedy and count+r.n>U:
            spans.append((start,i))
            start=i
            count=0
        count+=r.n
    if requests:
        spans.append((start,len(requests)))
    return spans
