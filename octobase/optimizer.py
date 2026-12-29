"""Full BF16 for Group B. Shares only tensor math with Direct, never its proposer."""
import os, math, gc, time, json, shutil
from dataclasses import dataclass
from types import SimpleNamespace
from collections import Counter
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from runtime import OUT, MODEL, save
@dataclass
class TrainSample:
    prompt_ids: list[int]
    completion_ids: list[int]
    advantage: float
    weight: float                       # fraction of the global loss this sample carries
    allowed_ids: list[int] | None = None  # restricted softmax (choices)
    role: str = 'solver'


class Learner:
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

    def _forward(self, batch: list[TrainSample]):
        """Left-padded forward; returns per-token log-probs of completions [B, C] and a mask.
        The lm_head runs only on real completion tokens (no prompt or padding positions)."""
        pad = self.tokenizer.pad_token_id
        seqs = [s.prompt_ids + s.completion_ids for s in batch]
        width = max(map(len, seqs))
        c = max(len(s.completion_ids) for s in batch)
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in seqs], device='cuda')
        attn = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], device='cuda')
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        hidden = self._body(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False).last_hidden_state
        hidden = hidden[:, width - c - 1:-1]          # states predicting the last c tokens
        labels = ids[:, width - c:]
        mask = torch.zeros_like(labels, dtype=torch.bool)
        for i, s in enumerate(batch):
            mask[i, c - len(s.completion_ids):] = True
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
                local += [lut.get(t, 0) for t in s.completion_ids]   # labels index into the allowed set
            allowed = torch.tensor(rows, device='cuda')
            flat_labels = torch.tensor(local, device='cuda')
        flat = self._token_logprobs(hidden[mask], flat_labels, allowed)
        out = torch.zeros(labels.shape, dtype=flat.dtype, device=flat.device)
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

# Chunked float32 math, BF16 moment storage. Error feedback preserves sub-ULP updates.
@torch.no_grad()
def update(w,m,v,err,g,lr,n):
    m1=m.float().mul_(.9).add_(g,alpha=.1)
    v1=v.float().mul_(.999).addcmul_(g,g,value=.001)
    m.copy_(m1)
    v.copy_(v1)
    delta=err.float().addcdiv_(m1,v1.sqrt_().div_(math.sqrt(1-.999**n)).add_(1e-8),
                                 value=-lr/(1-.9**n))
    old=w.float()
    w.copy_(old+delta)
    err.copy_(delta.sub_(w.float().sub_(old)))

def chunks(t):
    return t.view(-1).split(2**22)
def groups(learner):
    keys=[];size=0
    for k,t in learner.params.items():
        if keys and size+t.numel()>96000000:
            yield keys
            keys=[]; size=0
        keys.append(k); size+=t.numel()
    if keys:yield keys

def write_shard(p,d):
    with open(p,'wb') as f:
        torch.save(d,f)
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)

def finite(t):
    return torch.stack([torch.isfinite(piece).all() for piece in chunks(t)]).all()


class Online(Learner):
    def __init__(self,engine,dual):
        self.e=engine
        self.tokenizer=engine.tok
        self.temperature=.8
        self.local=torch.cuda.get_device_properties(0).total_memory<35*2**30
        self.offload=self.local or dual
        self.cfg=SimpleNamespace(train_token_budget=int(os.getenv('TRAIN_TOKENS',2048 if self.local else 6144)))
        self.HEAD_CHUNK=256 if self.local else 512
        self.buf={n:x.detach().clone() for n,x in engine.net.named_buffers()}
        self.hf=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                                   device_map={'':'cpu' if self.offload else 'cuda:0'})
        self.hf.config.use_cache=False
        self.hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.params=dict(self.hf.named_parameters())
        assert sum(p.numel() for p in self.params.values())>3_000_000_000
        self._body,self._head=self.hf.model,self.hf.lm_head
        self.policies=['solver','proposer'] if dual else ['solver']
        self.states={r:{} for r in self.policies}
        self.steps={r:0 for r in self.policies}
        self.active='solver'
        self.frozen={k:p.detach().clone() for k,p in self.params.items()} if self.offload else None
        self.other={k:p.detach().clone() for k,p in self.params.items()} if dual else None
        self.e.label='solver-0'
        self.base=None
        print('ENGINE',self.policies,self.offload,self.cfg.train_token_budget)

    def select(self,r):
        if r==self.active:return
        assert r in self.policies and self.other
        for k,p in self.params.items():
            p.data,self.other[k]=self.other[k],p.data
        self.active=r

    @torch.no_grad()
    def serve(self,r='solver'):
        if r=='base':
            weights=self.frozen
            assert weights
            name='base'
        else:
            self.select(r)
            weights=self.params
            name=r+'-'+str(self.steps[r])
        if self.e.label==name:return
        self.e.net.load_weights(iter(weights.items()))
        check='model.layers.0.self_attn.o_proj.weight'
        assert torch.equal(self.e.net.model.layers[0].self_attn.o_proj.weight,weights[check].cuda())
        self.e.label=name

    def sleep(self):
        torch.cuda.synchronize()
        self.e.llm.sleep(level=2)
        self.e.label=None
        torch.cuda.empty_cache()
        self.hf.cuda()

    def wake(self):
        self.hf.zero_grad(set_to_none=True)
        self.hf.eval()
        if self.offload:self.hf.cpu()
        torch.cuda.empty_cache()
        self.e.llm.wake_up()
        for k,t in self.e.net.named_buffers():t.copy_(self.buf[k])
        self.serve(self.active)

    @torch.no_grad()
    def probe_logp(self,pairs):
        self.select('solver')
        self.sleep()
        self.hf.eval()
        rows=[TrainSample(self.tokenizer.encode(p,add_special_tokens=False),self.tokenizer.encode(a,add_special_tokens=False),1,1) for p,a in pairs]
        res={}
        for batch in self.batches(rows):
            lp,mask=self._forward(batch)
            res.update(zip(map(id,batch),((lp*mask).sum(1)/mask.sum(1)).tolist()))
        self.wake()
        return [res[id(s)] for s in rows]

    @torch.no_grad()
    def reference(self,batches):
        # Load the frozen model once per worker. Keep it on CPU between phases.
        if self.base is None:
            self.base=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
                                                          device_map={'':'cpu'}).eval().requires_grad_(False)
        self.base.cuda()
        self._body,self._head=self.base.model,self.base.lm_head
        refs=[self._forward(b)[0] for b in batches]
        self._body,self._head=self.hf.model,self.hf.lm_head
        if self.local:self.base.cpu()
        else:self.base=None
        return refs

    def train(self,r,rows):
        self.select(r)
        counts=Counter(x['role'] for x in rows)
        live=[TrainSample(self.tokenizer.encode(x['prompt'],add_special_tokens=False),x['ids'],x['adv'],
                          1/(len(counts)*counts[x['role']]),role=x['role'].split('-')[0]) for x in rows if x['ids'] and x['adv']]
        if not live:return dict(grad=0,live=0)
        batches=self.batches(live)
        self.sleep()
        refs=self.reference(batches) if self.steps[r] else [None]*len(batches)
        self.hf.train()
        self.hf.zero_grad(set_to_none=True)
        kl_sum=torch.zeros((),device='cuda')
        for batch,ref in zip(batches,refs):
            cur,mask=self._forward(batch)
            adv=torch.tensor([x.advantage for x in batch],device='cuda')[:,None]
            w=torch.tensor([x.weight for x in batch],device='cuda')
            delta=(ref-cur) if ref is not None else torch.zeros_like(cur)
            kl=delta.exp()-delta-1
            kl_sum+=(kl.detach()*mask).sum()
            loss=-adv*(cur-cur.detach()).exp()+.001*kl
            (((loss*mask).sum(1)/mask.sum(1))*w).sum().backward()
        grad=float(torch.nn.utils.clip_grad_norm_(self.hf.parameters(),1.,error_if_nonfinite=True))
        assert math.isfinite(grad) and grad>0
        self.steps[r]+=1
        state=self.states[r]
        with torch.no_grad():
            for k,p in self.params.items():
                if k not in state:
                    state[k]=[torch.zeros_like(p,device='cpu' if self.offload else 'cuda') for _ in range(3)]
                for w,m,v,err,g in zip(chunks(p),*map(chunks,state[k]),chunks(p.grad),strict=True):
                    if self.offload:
                        buffers=[t.cuda() for t in (m,v,err)]
                        update(w,*buffers,g.float(),1.e-6,self.steps[r])
                        for dst,src in zip((m,v,err),buffers):dst.copy_(src)
                    else:update(w,m,v,err,g.float(),1.e-6,self.steps[r])
                p.grad=None
        self.wake()
        return dict(grad=grad,live=len(live),kl=float(kl_sum)/sum(len(s.completion_ids) for s in live),batches=len(batches))

    def tensors(self,r):
        weights=self.params if self.active==r else self.other
        yield 'weights',weights
        if self.steps[r]:
            for i,name in enumerate(['m','v','residual']):
                yield name,{k:x[i] for k,x in self.states[r].items()}

    @torch.no_grad()
    def snapshot(self,meta):
        root=OUT/'ckpt'
        root.mkdir(parents=True,exist_ok=True)
        dest=root/('round-%06d'%meta['step'])
        if dest.exists():return
        tmp=dest.with_suffix('.partial')
        tmp.mkdir(exist_ok=True)
        start=time.monotonic()
        sizes={}
        for r in self.policies:
            for name,tensors in self.tensors(r):
                for j,ks in enumerate(groups(self)):
                    t={k:tensors[k].detach().cpu() for k in ks}
                    if not all(finite(x) for x in t.values()):raise FloatingPointError(name)
                    p=tmp/f'{r}-{name}-{j:03}.pt'
                    write_shard(p,t)
                    sizes[p.name]=p.stat().st_size
                    del t
        save(tmp/'meta.json',dict(config=meta,steps=self.steps,sizes=sizes))
        os.replace(tmp,dest)
        save(root/'latest.json',dest.name)
        for old in sorted(root.glob('round-??????'))[:-2]:
            shutil.rmtree(old)
        print('SNAPSHOT',dest.name,self.steps,round(time.monotonic()-start,2))

    @torch.no_grad()
    def restore(self,verify=False):
        root=OUT/'ckpt'
        if not (root/'latest.json').exists():return
        d=root/json.loads((root/'latest.json').read_text())
        record=json.loads((d/'meta.json').read_text())
        assert sorted(record['steps'])==sorted(self.policies)
        self.steps=record['steps']
        for r in self.policies:
            if self.steps[r] and not self.states[r]:
                self.states[r]={k:[torch.empty_like(v) for _ in range(3)] for k,v in self.params.items()}
            for name,tensors in self.tensors(r):
                for j,ks in enumerate(groups(self)):
                    p=d/f'{r}-{name}-{j:03}.pt'
                    assert p.stat().st_size==record['sizes'][p.name]
                    t=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
                    assert set(t)==set(ks)
                    for k,x in t.items():
                        if verify:assert torch.equal(tensors[k],x.to(tensors[k].device))
                        else:tensors[k].copy_(x)
                    del x,t
        self.e.label=None
        self.serve()
        print('RESTORED',d.name,self.steps,verify)
        return record['config']
