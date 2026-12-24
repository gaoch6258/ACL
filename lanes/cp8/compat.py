"""Qwen3 attention backport for the existing Crater vLLM V0 image only."""
def register():
    import inspect,types,sys
    from vllm import ModelRegistry
    from vllm.model_executor.models import qwen2
    source=inspect.getsource(qwen2)
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)
    replace('self.head_dim = hidden_size // self.total_num_heads','''self.head_dim = 128
        self.q_norm = RMSNorm(128, eps=1e-6)
        self.k_norm = RMSNorm(128, eps=1e-6)''')
    replace('bias=True,','bias=False,')
    replace('q, k = self.rotary_emb(positions, q, k)','''q = self.q_norm(q.reshape(-1,128)).view_as(q)
        k = self.k_norm(k.reshape(-1,128)).view_as(k)
        q, k = self.rotary_emb(positions, q, k)''')
    module=types.ModuleType(qwen2.__package__+'.q23')
    module.__package__=qwen2.__package__
    module.__file__=qwen2.__file__
    sys.modules[module.__name__]=module
    exec(compile(source,module.__file__,'exec'),module.__dict__)
    ModelRegistry.register_model('Qwen3ForCausalLM',module.Qwen2ForCausalLM)
