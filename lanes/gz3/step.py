"""Single-update hardware/algorithm checks. No long-run training or scheduler entry point."""
import gc
import math
import os
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file, load_file
from runtime import OUT, save

def normalize(xs):
    x=torch.tensor(xs,dtype=torch.float64)
    if len(x)<2 or x.std()<1.e-9:
        return [0.]*len(xs)
    return ((x-x.mean())/(x.std()+1e-6)).tolist()

def group(prompt,rows,rewards,role='solver',raw=False):
    assert len(rows)==len(rewards)
    adv=rewards if raw else normalize(rewards)
    return [dict(prompt=prompt,ids=x['ids'],adv=float(a),role=role) for a,x in zip(adv,rows)]

class Full:
    """All weights trainable. Immutable base on CPU, first AdamW step with zero initial moments."""
    def __init__(self,e):
        self.e=e
        self.hf=AutoModelForCausalLM.from_pretrained('/model',torch_dtype=torch.bfloat16,attn_implementation='sdpa')
        self.hf.config.use_cache=False
        self.hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.base={n:p.detach().clone() for n,p in self.hf.named_parameters()}
    def use(self,label='base'):
        if self.e.label==label: return
        weights=self.base if label=='base' else load_file(OUT/'weights'/(label+'.safetensors'))
        assert set(weights)==set(self.base)
        self.e.net.load_weights(iter(weights.items()))
        self.e.label=label
    def enter(self,training):
        self.use()
        self.e.llm.sleep(level=1)
        torch.cuda.empty_cache()
        self.hf.cuda().train(training)
    def leave(self):
        self.hf.zero_grad(set_to_none=True)
        self.hf.cpu()
        with torch.no_grad():
            for n,p in self.hf.named_parameters():
                p.copy_(self.base[n])
        gc.collect()
        torch.cuda.empty_cache()
        self.e.llm.wake_up()
    def loss(self,ids,tokens):
        x=torch.tensor(ids+tokens,device='cuda')
        h=self.hf.model(input_ids=x[None,:-1],use_cache=False).last_hidden_state[0,len(ids)-1:]
        y=x[len(ids):]
        # Avoid materializing [sequence, vocabulary] for long solutions.
        def ce(h,y):
            return torch.nn.functional.cross_entropy(self.hf.lm_head(h).float(),y,reduction='sum')
        out=0.
        for i in range(0,len(y),128):
            pair=(h[i:i+128],y[i:i+128])
            out=out+(torch.utils.checkpoint.checkpoint(ce,*pair,use_reentrant=False) if self.hf.training else ce(*pair))
        return out/len(y)
    @torch.no_grad()
    def probe_logp(self,pairs):
        self.enter(False)
        try:
            return [-self.loss(self.e.tok.encode(p,add_special_tokens=False),self.e.tok.encode(a,add_special_tokens=False)).item()
                    for p,a in pairs]
        finally:
            self.leave()
    def update(self,label,samples):
        t=time.time()
        counts=Counter(s['role'] for s in samples)
        live=[s for s in samples if abs(s['adv'])>1e-8 and s['ids']]
        assert live, ('no trainable advantage',label)
        print('BACKWARD',label,len(live),sum(len(s['ids']) for s in live),flush=True)
        self.enter(True)
        try:
            for s in live:
                loss=self.loss(self.e.tok.encode(s['prompt'],add_special_tokens=False),s['ids'])
                # First on-policy GRPO step has ratio 1, zero KL derivative at theta_ref.
                (loss*(s['adv']/counts[s['role']]/len(counts))).backward()
            grad=float(torch.nn.utils.clip_grad_norm_(self.hf.parameters(),1.,error_if_nonfinite=True))
            assert math.isfinite(grad) and grad>0,label
            changed=torch.zeros((),device='cuda',dtype=torch.int64)
            with torch.no_grad():
                for n,p in self.hf.named_parameters():
                    assert p.grad is not None,n
                    for a,g in zip(p.view(-1).split(4194304),p.grad.view(-1).split(4194304)):
                        v=g.float()
                        w=(a.float()-1e-6*v/(v.abs()+1e-8)).to(a.dtype)
                        changed+=(w!=a).sum()
                        a.copy_(w)
            count=int(changed)
            assert count>0,label
            path=OUT/'weights'/(label+'.safetensors')
            path.parent.mkdir(exist_ok=True)
            self.hf.zero_grad(set_to_none=True)
            self.hf.cpu()
            save_file({n:p.detach() for n,p in self.hf.named_parameters()},str(path)+'.tmp')
            os.replace(str(path)+'.tmp',path)
            info=dict(name=label,grad=grad,changed=count,roles=dict(counts),live=dict(Counter(s['role'] for s in live)),
                      tokens=sum(len(s['ids']) for s in live),sec=round(time.time()-t,2))
            save(OUT/'updates'/(label+'.json'),info)
            print('UPDATED',info,flush=True)
        finally:
            self.leave()
