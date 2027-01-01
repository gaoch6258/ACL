"""One fresh vLLM V0 process per pass. Return aggregates and private comparison digests only."""
import hashlib, json, os, sys
from pathlib import Path
import torch
from contracts import knight_input, PREFILL
from heldout import Panel
from runtime import CAP, Engine

def require(ok, what):
    if not ok:raise RuntimeError(what)

@torch.inference_mode()
def merge(net, tensors):
    """LoRA default Solver on packed TP1 projections. The initial adapter has zero B."""
    require(len(net.model.layers)==36,'unexpected Qwen3 depth')
    count=0
    for idx,layer in enumerate(net.model.layers):
        attn=layer.self_attn
        fused=attn.qkv_proj.weight
        weights=(*fused.split((4096,1024,1024),dim=0),attn.o_proj.weight)
        for name,w in zip(('q_proj','k_proj','v_proj','o_proj'),weights):
            require(w.dtype==torch.bfloat16,'not BF16')
            stem=f'base_model.model.model.layers.{idx}.self_attn.{name}.lora_'
            if tensors is None:
                a=torch.empty(16,w.shape[1],device=w.device,dtype=torch.float32)
                torch.nn.init.kaiming_uniform_(a,a=5**.5)
                b=torch.zeros(w.shape[0],16,device=w.device,dtype=torch.float32)
            else:
                a,b=(tensors[stem+x+'.default.weight'].to(w.device) for x in 'AB')
            merged=(w.float()+(b @ a)*2.).to(w.dtype)
            if tensors is None:require(torch.equal(merged,w),'initial adapter changed Base')
            w.copy_(merged)
            count+=2
    require(tensors is None or count==len(tensors),'unused tensors')
