"""Qwen3 for vLLM 0.7.3 (which predates it): Qwen2 plus per-head RMSNorm on q and k, an explicit
head_dim and no qkv bias. Needs a transformers that knows Qwen3Config (pair.strong_pythonpath).

The model reuses vLLM's Qwen2 implementation; only the attention block differs, and Qwen2's
decoder layer looks its attention class up in the qwen2 module, so it is swapped there during
construction. Weight loading and LoRA packing are Qwen2's.
"""
from __future__ import annotations

import functools

import torch
from torch import nn


def _attention_cls():
    from vllm.attention import Attention, AttentionType
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding import get_rope

    class Qwen3Attention(nn.Module):
        def __init__(self, hidden_size, num_heads, num_kv_heads, max_position=4096 * 32, rope_theta=10000,
                     cache_config=None, quant_config=None, rope_scaling=None, prefix='',
                     attn_type=AttentionType.DECODER, *, config):
            super().__init__()
            tp = get_tensor_model_parallel_world_size()
            self.num_heads = num_heads // tp
            self.num_kv_heads = max(1, num_kv_heads // tp)
            self.head_dim = getattr(config, 'head_dim', None) or hidden_size // num_heads
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim
            self.qkv_proj = QKVParallelLinear(hidden_size, self.head_dim, num_heads, num_kv_heads,
                                              bias=getattr(config, 'attention_bias', False),
                                              quant_config=quant_config, prefix=f'{prefix}.qkv_proj')
            self.o_proj = RowParallelLinear(num_heads * self.head_dim, hidden_size, bias=False,
                                            quant_config=quant_config, prefix=f'{prefix}.o_proj')
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.rotary_emb = get_rope(self.head_dim, rotary_dim=self.head_dim, max_position=max_position,
                                       base=rope_theta, rope_scaling=rope_scaling)
            self.attn = Attention(self.num_heads, self.head_dim, self.head_dim ** -0.5,
                                  num_kv_heads=self.num_kv_heads, cache_config=cache_config,
                                  quant_config=quant_config, prefix=f'{prefix}.attn', attn_type=attn_type)

        def forward(self, positions, hidden_states, kv_cache, attn_metadata):
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = self.q_norm(q.reshape(-1, self.head_dim)).view(q.shape)
            k = self.k_norm(k.reshape(-1, self.head_dim)).view(k.shape)
            q, k = self.rotary_emb(positions, q, k)
            out, _ = self.o_proj(self.attn(q, k, v, kv_cache, attn_metadata))
            return out

    return Qwen3Attention


def register():
    from vllm import ModelRegistry
    from vllm.model_executor.models import qwen2

    if 'Qwen3ForCausalLM' in ModelRegistry.get_supported_archs():
        return
    attention = _attention_cls()

    class Qwen3ForCausalLM(qwen2.Qwen2ForCausalLM):
        def __init__(self, *, vllm_config, prefix=''):
            original = qwen2.Qwen2Attention
            qwen2.Qwen2Attention = functools.partial(attention, config=vllm_config.model_config.hf_config)
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                qwen2.Qwen2Attention = original

    ModelRegistry.register_model('Qwen3ForCausalLM', Qwen3ForCausalLM)
