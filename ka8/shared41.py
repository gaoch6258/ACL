"""Single GPU, frozen BF16 weights only. Keep the learner and generation adapters separate."""
import torch,hashlib

def fingerprint(t):
    d=hashlib.sha256()
    for part in t.detach().view(-1).split(16*1024*1024):
        d.update(memoryview(part.view(torch.uint8).cpu().numpy()))
    return d.digest()

def base(module):
    return getattr(module,'base_layer',module).weight

def layers(hf):
    for layer in hf.model.layers:
        a,m=layer.self_attn,layer.mlp
        yield [base(x) for x in (a.q_proj,a.k_proj,a.v_proj,a.o_proj,m.gate_proj,m.up_proj,m.down_proj)]

@torch.no_grad()
def stage(group):
    model=group[0].model
    assert all(b.model is model for b in group)
    hf=model.base_model.model
    assert len(hf.model.layers)==32
    params=[p for layer in layers(hf) for p in layer]+[base(hf.model.embed_tokens),base(hf.lm_head)]
    assert len(set(map(id,params)))==226
    assert not any(id(p) in {id(x) for b in group for x in b.params.values()} for p in params)
    for p in params:
        assert not p.requires_grad and p.is_cuda and p.dtype==torch.bfloat16
        p._base_digest=fingerprint(p.data)
        p._base_shape=tuple(p.shape)
        p.data=torch.empty(0,dtype=p.dtype,device="cpu")
    torch.cuda.empty_cache()
    print("SHARED41 staged",len(params),torch.cuda.mem_get_info(),flush=True)
    return hf

@torch.no_grad()
def bind(hf,backend):
    engine=backend.llm.llm_engine
    runner=engine.model_executor.driver_worker.model_runner
    v=runner.model
    assert len(v.model.layers)==len(hf.model.layers)==32
    def tie(p,src):
        assert not p.requires_grad and not p.is_cuda
        assert src.is_cuda and src.dtype==p.dtype and tuple(src.shape)==p._base_shape and src.is_contiguous()
        # An independent normal tensor view also works for inference-mode storage.
        t=torch.empty(0,device=src.device,dtype=src.dtype)
        t.set_(src.untyped_storage(),src.storage_offset(),src.size(),src.stride())
        assert not t.is_inference() and t.data_ptr()==src.data_ptr()
        assert p._base_digest==fingerprint(t),('base mismatch',p._base_shape)
        p.data=t
        assert not p.requires_grad and p.data_ptr()==src.data_ptr()
    for params,layer in zip(layers(hf),v.model.layers,strict=True):
        a,m=layer.self_attn,layer.mlp
        qkv=base(a.qkv_proj).split([p._base_shape[0] for p in params[:3]],0)
        gu=base(m.gate_up_proj).split([p._base_shape[0] for p in params[4:6]],0)
        for p,w in zip(params,(*qkv,base(a.o_proj),*gu,base(m.down_proj)),strict=True):tie(p,w)
    for p,w in [(base(hf.model.embed_tokens),base(v.model.embed_tokens)),(base(hf.lm_head),base(v.lm_head))]:
        tie(p,w[:p._base_shape[0]])
    assert all(p.is_cuda for p in hf.parameters())
    print("SHARED41 frozen matrices verified",226,torch.cuda.mem_get_info(),flush=True)
