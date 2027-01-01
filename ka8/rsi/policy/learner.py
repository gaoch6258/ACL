"""LoRA policy: tokenisation, log-probabilities and the shared policy-gradient update."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.checkpoint import checkpoint

from rsi.core.config import PolicyConfig


@dataclass
class TrainSample:
    prompt_ids: list[int]
    completion_ids: list[int]
    advantage: float
    weight: float                       # fraction of the global loss this sample carries
    allowed_ids: list[int] | None = None  # restricted softmax (choices)
    role: str = 'solver'


class Learner:
    def __init__(self, cfg: PolicyConfig, temperature: float = 0.8):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg = cfg
        self.fast = os.getenv('RSI_REUSE_BATCH') == '1'
        self.temperature = temperature
        cap = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
        self.dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(
            cfg.dtype, torch.bfloat16 if cap >= 8 else torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, padding_side='left')
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=self.dtype, attn_implementation='sdpa',device_map={'':torch.cuda.current_device()})
        eos = base.generation_config.eos_token_id
        self.eos_ids = sorted({eos} if isinstance(eos, int) else set(eos))
        self.model = get_peft_model(base, LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
                                                     target_modules=cfg.lora_targets, lora_dropout=0.0,
                                                     task_type='CAUSAL_LM')).cuda()
        # LoRA weights train in fp32; PEFT casts activations to the adapter dtype.
        self.params = {k: v for k, v in self.model.named_parameters() if v.requires_grad}
        for v in self.params.values():
            v.data = v.data.float()
        if cfg.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            self.model.enable_input_require_grads()
        self.opt = torch.optim.AdamW(self.params.values(), lr=cfg.lr, weight_decay=0.0, fused=True)
        self._role_grads: dict[str, dict] = {}      # role -> accumulated gradient (role_balance only)
        self._role_weight: dict[str, float] = {}    # role -> summed loss weight since the last step
        self.last_role_norms: dict[str, float] = {}
        inner = self.model.base_model.model
        self._body, self._head = inner.model, inner.lm_head

    # --- text ----------------------------------------------------------------------------
    def render(self, prompt) -> str:
        if isinstance(prompt, str):
            return prompt
        return self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    # --- log-probabilities -------------------------------------------------------------
    HEAD_CHUNK = 2048  # completion tokens per lm_head slice: 2048 x 152k vocab x fp32 ~ 1.2 GiB

    def _token_logprobs(self, hidden, labels, allowed):
        """Temperature-scaled log-probs of labels for flat token rows [N, H], sliced to bound vocab memory."""
        def piece(h, y, a):
            logits = self._head(h).float() / self.temperature
            if a is not None:
                logits = logits.gather(-1, a)
            return logits.gather(-1, y[:, None]).squeeze(-1) - logits.logsumexp(-1)
        out = []
        for s in range(0, hidden.size(0), self.HEAD_CHUNK):
            h, y = hidden[s:s + self.HEAD_CHUNK], labels[s:s + self.HEAD_CHUNK]
            a = allowed[s:s + self.HEAD_CHUNK] if allowed is not None else None
            if torch.is_grad_enabled():
                out.append(checkpoint(piece, h, y, a, use_reentrant=False))
            else:
                out.append(piece(h, y, a))
        return torch.cat(out, 0)

    def _inputs(self, batch: list[TrainSample]):
        """Build the exact same padded batch once for the frozen and trainable passes."""
        pad = self.tokenizer.pad_token_id
        seqs = [s.prompt_ids + s.completion_ids for s in batch]
        width = max(map(len, seqs))
        c = max(len(s.completion_ids) for s in batch)
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in seqs], device='cuda')
        attn = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], device='cuda')
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        labels = ids[:, width - c:]
        lens = torch.tensor([len(s.completion_ids) for s in batch], device=ids.device)
        mask = torch.arange(c,device=ids.device)[None,:] >= (c - lens[:,None])
        allowed = None
        flat_labels = labels[mask]
        if any(s.allowed_ids for s in batch):
            if not all(s.allowed_ids for s in batch):
                raise ValueError('mixed restricted and free samples in one batch')
            rows, local = [], []
            for i, s in enumerate(batch):
                lut = {t: j for j, t in enumerate(s.allowed_ids)}
                n = len(s.completion_ids)
                rows += [s.allowed_ids] * n
                local += [lut[t] for t in s.completion_ids]   # never silently relabel a masked token
            allowed = torch.tensor(rows, device='cuda')
            flat_labels = torch.tensor(local, device='cuda')
        return ids, attn, pos, c, mask, flat_labels, allowed

    def _forward(self, inputs):
        ids, attn, pos, c, mask, flat_labels, allowed = inputs
        hidden = self._body(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False).last_hidden_state
        hidden = hidden[:, ids.size(1) - c - 1:-1]          # states predicting the last c tokens
        flat = self._token_logprobs(hidden[mask], flat_labels, allowed)
        out = torch.zeros(mask.shape, dtype=flat.dtype, device=flat.device)
        out = out.masked_scatter(mask, flat)
        return out, mask

    # --- update --------------------------------------------------------------------------
    def batches(self, samples: list[TrainSample]):
        """Group by role and allowed-set width (0 = free), sort by length, and cut to the padded-token budget."""
        out = []
        key = lambda s: (s.role, len(s.allowed_ids) if s.allowed_ids else 0)
        for k in sorted({key(s) for s in samples}):
            group = sorted((s for s in samples if key(s) == k),
                           key=lambda s: len(s.prompt_ids) + len(s.completion_ids))
            cur, longest = [], 0
            for s in group:
                n = len(s.prompt_ids) + len(s.completion_ids)
                if cur and max(longest, n) * (len(cur) + 1) > self.cfg.train_token_budget:
                    out.append(cur)
                    cur, longest = [], 0
                cur.append(s)
                longest = max(longest, n)
            if cur:
                out.append(cur)
        return out

    def accumulate(self, samples: list[TrainSample]) -> dict:
        """Backpropagate the weighted loss of these samples into LoRA gradients.

        stats['roles'][role] = local samples, completion tokens, padded tokens, micro-batches, seconds and
        the norm of the gradient this role adds (before all-reduce and clipping) - a diagnostic of which
        action kind dominates the clipped update."""
        import time
        stats = dict(tokens=0, samples=0, kl=0.0, roles={})
        # Retain individual fp32 reductions and the exact host accumulation order.
        # Only transfer them once at the end of the update.
        pending_stats = []
        samples = [s for s in samples if (s.advantage != 0 or getattr(self,'keep_zero_kl',False)) and s.weight > 0 and s.completion_ids]
        self.model.train()
        before = None
        for batch in self.batches(samples) + [None]:
            role = batch[0].role if batch else None
            if before is not None and role != before[0]:       # role finished: measure its gradient increment
                torch.cuda.synchronize()
                r = stats['roles'][before[0]]
                delta = {k: (v.grad if v.grad is not None else torch.zeros_like(v)) - before[1][k]
                         for k, v in self.params.items()}
                r['grad'] = math.sqrt(float(torch.stack([d.pow(2).sum() for d in delta.values()]).sum()))
                r['sec'] = round(r['sec'] + time.time() - before[2], 3)
                if self.cfg.role_balance:                      # set the increment aside; .grad goes back to before
                    if self.fast:
                        buf = self._role_grads.get(before[0])
                        if buf is None:
                            self._role_grads[before[0]] = delta
                        else:
                            torch._foreach_add_(list(buf.values()), list(delta.values()))
                        # The snapshots are independent clones and no longer needed.
                        for k, v in self.params.items():
                            v.grad = before[1][k]
                    else:
                        buf = self._role_grads.setdefault(before[0], {k: torch.zeros_like(v) for k, v in self.params.items()})
                        for k, v in self.params.items():
                            buf[k] += delta[k]
                            v.grad = before[1][k].clone()
                before = None
            if batch is None:
                break
            if before is None:
                snap = {k: (v.grad.detach().clone() if v.grad is not None else torch.zeros_like(v)) for k, v in self.params.items()}
                before = (role, snap, time.time())
                stats['roles'].setdefault(role, dict(samples=0, tokens=0, padded=0, batches=0, sec=0.0))
            inputs = self._inputs(batch)
            with torch.no_grad(), self.model.disable_adapter():
                ref, _ = self._forward(inputs)
            if hasattr(self,'stage_anchor'):
                # Only B. Evaluate a fixed adapter before constructing the current autograd graph.
                with torch.no_grad():
                    old={k:v.detach().clone() for k,v in self.params.items()}
                    try:
                        for k,v in self.params.items():v.copy_(self.stage_anchor[k])
                        anchor,_=self._forward(inputs)
                    finally:
                        for k,v in self.params.items():v.copy_(old[k])
                    del old
            cur, mask = self._forward(inputs if self.fast else self._inputs(batch))
            adv = torch.tensor([s.advantage for s in batch], device='cuda')[:, None]
            w = torch.tensor([s.weight for s in batch], device='cuda')
            diff = ref - cur
            per_tok = -adv * (cur - cur.detach()).exp() + self.cfg.kl_coef * (diff.exp() - diff - 1)
            if hasattr(self,'stage_anchor'):
                # Same sampled-token KL approximation as the original reference penalty.
                gap=anchor-cur
                penalty=gap.exp()-gap-1
                per_tok=per_tok+self.stage_beta*penalty
                stats.setdefault("stage_kl_sum",[]).append((penalty.detach()*mask).sum())
            per_seq = (per_tok * mask).sum(1) / mask.sum(1)
            (per_seq * w).sum().backward()
            r = stats['roles'][role]
            with torch.no_grad():
                pending_stats.append((role, w.sum(), ((diff.exp() - diff - 1) * mask).sum()))
            r['samples'] += len(batch)
            ntokens = sum(len(s.completion_ids) for s in batch)
            r['tokens'] += ntokens
            r['padded'] += len(batch) * max(len(s.prompt_ids) + len(s.completion_ids) for s in batch)
            r['batches'] += 1
            stats['tokens'] += ntokens
            stats['samples'] += len(batch)
        if pending_stats:
            pairs = torch.stack([v for _,w,k in pending_stats for v in (w,k)]).view(-1,2).tolist()
            for (role,_,_), (weight, kl) in zip(pending_stats, pairs, strict=True):
                self._role_weight[role] = self._role_weight.get(role, 0.0) + weight
                stats['kl'] += kl
        if "stage_kl_sum" in stats:
            stats["stage_kl"]=torch.stack(stats.pop("stage_kl_sum")).sum().item()/max(1,stats["tokens"])
            assert math.isfinite(stats["stage_kl"])
        self.model.eval()
        return stats

    def _balance(self, comm):
        """g = sum_r w_r * g_r / |g_r|, with g_r and w_r summed over ranks and w normalised to 1.

        One-token decisions otherwise carry gradients ~100x those of long answers and fix the update
        direction; balancing gives every role the share its loss weight assigns it."""
        mine = {r: self._role_weight.get(r, 0.0) for r in set(self._role_grads) | set(self._role_weight)}
        allw = {}
        for part in comm.all_gather(mine):
            for r, x in part.items():
                allw[r] = allw.get(r, 0.0) + x
        total = sum(allw.values())
        combined = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.last_role_norms = {}
        for r in sorted(allw):
            buf = self._role_grads.get(r) or {k: torch.zeros_like(v) for k, v in self.params.items()}
            ts = [buf[k] for k in self.params]
            comm.all_reduce_(ts)
            norm = math.sqrt(float(torch.stack([t.pow(2).sum() for t in ts]).sum()))
            self.last_role_norms[r] = norm
            if norm > 0 and math.isfinite(norm) and total > 0:
                share = self.role_shares[r] if hasattr(self, "role_shares") else allw[r] / total
                scale = share / norm
                if self.fast:
                    # Keep multiply and add separate, including float32 rounding.
                    torch._foreach_add_(list(combined.values()), torch._foreach_mul(ts, scale))
                else:
                    for k in self.params:
                        combined[k] += scale * buf[k]
        for k, v in self.params.items():
            v.grad = combined[k]
        self._role_grads, self._role_weight = {}, {}

    def step(self, comm) -> float:
        if self.cfg.role_balance:
            self._balance(comm)
            norm = torch.nn.utils.clip_grad_norm_(list(self.params.values()), self.cfg.grad_clip).item()
            if math.isfinite(norm) and norm > 0:
                self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            return norm
        self._role_weight = {}
        grads = []
        for v in self.params.values():
            if v.grad is None:
                v.grad = torch.zeros_like(v)
            grads.append(v.grad)
        comm.all_reduce_(grads)
        norm = torch.nn.utils.clip_grad_norm_(list(self.params.values()), self.cfg.grad_clip).item()
        if math.isfinite(norm) and norm > 0:
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return norm

    # --- persistence ---------------------------------------------------------------------
    def adapter_state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.params.items()}

    def load_state(self, adapter: dict, optimizer: dict | None):
        with torch.no_grad():
            for k, v in self.params.items():
                v.copy_(adapter[k])
        if optimizer is not None:
            self.opt.load_state_dict(optimizer)

    def save_adapter(self, path: str | Path):
        """PEFT directory for vLLM; weights cast back to the serving dtype."""
        path = Path(path)
        self.model.save_pretrained(str(path), safe_serialization=True)
        return str(path)


class Frozen:
    """Tokenizer, dtype and stop ids of a generation-only policy (no model weights on the training side)."""
    def __init__(self, cfg: PolicyConfig):
        import torch
        from transformers import AutoTokenizer, GenerationConfig
        cap = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
        self.dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(
            cfg.dtype, torch.bfloat16 if cap >= 8 else torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, padding_side='left')
        try:
            eos = GenerationConfig.from_pretrained(cfg.model).eos_token_id
        except OSError:
            eos = None
        eos = eos if eos is not None else self.tokenizer.eos_token_id
        self.eos_ids = sorted({eos} if isinstance(eos, int) else set(eos))
