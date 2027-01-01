from runtime import fmt
"""SoC v2: one frozen policy per rollout, with four existing balanced updates."""
import math, torch
from collections import Counter
from rsi.policy.learner import TrainSample
import lora_online as legacy
from lora_online import split_rows, CFG, OPTIONS

CFG.lr=1e-6
CFG.kl_coef=0.01
OPTIONS.update(lr=CFG.lr,kl=CFG.kl_coef,clip_low=.2,clip_high=.28,dual_clip=3.,revision='soc-exec-hard-v2-ppo',temperature=1.)

def objective(cur,old,ref,adv,mask):
    # SoC GRPO defaults. Bounded low-variance KL and dual clipping as in verl.
    ratio=(cur-old).clamp(-20,20).exp()
    vanilla=-adv*ratio
    clipped=-adv*ratio.clamp(.8,1.28)
    loss=torch.maximum(vanilla,clipped)
    loss=torch.where(adv<0,torch.minimum(-3.*adv,loss),loss)
    d=(ref-cur).clamp(-20,20)
    kl=(torch.expm1(d)-d).clamp(0,10)
    sat=(loss!=vanilla)
    return (loss+CFG.kl_coef*kl).masked_fill(~mask,0).sum(1),ratio.detach(),sat,kl.detach().masked_fill(~mask,0)

class Online(legacy.Online):
    def __init__(self,e,dual):
        assert not dual and CFG.role_balance and CFG.updates_per_round==4
        super().__init__(e,False)
        self.temperature=1.
        assert self.opt.param_groups[0]['lr']==CFG.lr

    def train(self,r,rows):
        self.select(r)
        parts=[]
        for part in split_rows(rows):
            counts=Counter(x['role'] for x in part)
            live=[]
            for x in part:
                if not x['ids'] or not x['adv']:continue
                z=TrainSample(self.tokenizer.encode(fmt(x['prompt']),add_special_tokens=False),x['ids'],
                               x['adv'],1/(len(counts)*counts[x['role']]),role=x['role'].split('-')[0])
                z.branch=x['role']
                live.append(z)
            parts.append(live)
        stats=dict(live=0,grad=0.,kl=0.,batches=0,norms=[],branch_norms=[],tokens=0,clip_n=0,ratios=[],old_step=self.steps[r])
        # Keep no activations and no second network. Precompute ALL four partitions first.
        self.model.eval()
        with torch.no_grad():
            for live in parts:
                for batch in self.batches(live):
                    lp,mask=self._forward(batch)
                    for x,v,m in zip(batch,lp,mask):
                        x.old=v[m].detach().clone()
        self.model.train()
        for live in parts:
            if not live:continue
            branch_norms={}
            for name in sorted(set(x.branch for x in live)):
                samples=[x for x in live if x.branch==name]
                role=samples[0].role
                weight=sum(x.weight for x in samples)
                ntok=sum(len(x.completion_ids) for x in samples)
                for batch in self.batches(samples):
                    with torch.no_grad(), self.model.disable_adapter():
                        ref,_=self._forward(batch)
                    cur,mask=self._forward(batch)
                    old=torch.zeros_like(cur).masked_scatter_(mask,torch.cat([x.old for x in batch]))
                    adv=cur.new_tensor([x.advantage for x in batch])[:,None]
                    per,ratio,saturated,kl=objective(cur,old,ref,adv,mask)
                    stats["kl"]+=kl.sum()
                    (per.sum()*(weight/ntok)).backward()
                    stats['batches']+=1
                    stats['live']+=len(batch)
                    stats['tokens']+=sum(len(x.completion_ids) for x in batch)
                    stats['clip_n']+=(saturated&mask).sum()
                    stats['ratios'].append((ratio[mask]-1).abs().max())
                # Sum sub-branch gradients before the unchanged role normalization.
                if role not in self._role_grads:
                    self._role_grads[role]={k:torch.zeros_like(v) for k,v in self.params.items()}
                buf=self._role_grads[role]
                self._role_weight[role]=self._role_weight.get(role,0.)+weight
                grads=[v.grad for v in self.params.values() if v.grad is not None]
                norm=float(torch.stack([torch.linalg.vector_norm(v) for v in grads]).norm()) if grads else 0.
                if not math.isfinite(norm):raise FloatingPointError(name)
                branch_norms[name]=norm
                for key,v in self.params.items():
                    if v.grad is not None:buf[key].add_(v.grad)
                self.opt.zero_grad(set_to_none=True)
            norm=self.step(self.comm)
            if not all(map(math.isfinite,[norm,*self.last_role_norms.values()])):raise FloatingPointError(r)
            self.steps[r]+=int(norm>0)
            stats['grad']=max(stats['grad'],norm)
            stats['branch_norms'].append(branch_norms)
            stats['norms'].append(dict(self.last_role_norms))
        self.model.eval()
        stats['kl']=float(stats['kl'])/max(1,stats['tokens'])
        stats['clip_n']=int(stats['clip_n'])
        stats['clip_fraction']=stats['clip_n']/max(1,stats['tokens'])
        vals=stats.pop('ratios')
        stats['max_ratio_delta']=float(torch.stack(vals).max()) if vals else 0.
        return stats

@torch.no_grad()
def probe(e,f,p):
    from vllm import SamplingParams
    f.serve()
    f.model.eval()
    ids=e.tok.encode(p,add_special_tokens=False)
    assert ids==f.tokenizer.encode(p,add_special_tokens=False)
    kwargs=dict(n=1,temperature=1.,seed=17,max_tokens=48,stop_token_ids=[128001],logprobs=1)
    o=e.llm.generate([dict(prompt_token_ids=ids)],SamplingParams(**kwargs),use_tqdm=False)[0].outputs[0]
    a=[z[i].logprob for i,z in zip(o.token_ids,o.logprobs)]
    lp,m=f._forward([TrainSample(ids,list(o.token_ids),1.,1.)])
    d=(lp[m].float().cpu()-torch.tensor(a)).abs()
    record=dict(n=len(a),mae=d.mean().item(),max=d.max().item(),p95=d.quantile(.95).item())
    print('P0_LOGPROB',record,flush=True)
    if not torch.isfinite(d).all() or record['mae']>.2 or record['p95']>.6:raise RuntimeError('rollout vs learner divergence')
    return record
