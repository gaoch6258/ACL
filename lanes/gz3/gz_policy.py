"""Independent adapters. Only the challenger uses clipped policy gradients."""
import torch
import lora_online as original
import ppo
from ppo import CFG, OPTIONS, probe
from rsi.policy.learner import TrainSample

CFG.lr=1e-5
OPTIONS.update(updates_per_round="phase-dependent")
OPTIONS.update(lr=CFG.lr,solver_lr=CFG.lr,proposer_lr=4e-5,revision='GZ3',pool_target=2000,challenge_steps=6,dpo_batch=8,dpo_max_steps=50,
               beta=2.,solver_sampling_temperature=.7,adam_betas=[.9,.95],solver_loss='DPO',
               scorer_temperature=1.,solver_schedule='linear per phase',kl=0.)

class Online(ppo.Online):
    def __init__(self,e,dual):
        assert dual
        original.Online.__init__(self,e,True)
        self.temperature=1.
        for role,(params,_) in list(self.states.items()):
            lr=OPTIONS[role+'_lr']
            self.states[role]=(params,torch.optim.AdamW(params.values(),lr=lr,betas=(.9,.95),weight_decay=0.))
        self.select('solver')
        assert not set(map(id,self.params.values())) & set(map(id,self.states['proposer'][0].values()))

    @torch.no_grad()
    def delta(self,ps,hs,hard):
        self.select('solver')
        self.model.eval()
        samples=[]
        for i,ans in enumerate(hard):
            for j,a in enumerate(ans):
                if not a['ids']:continue
                for p in (ps[i],hs[i]):
                    x=TrainSample(self.tokenizer.encode(p,add_special_tokens=False),a['ids'],1.,1.)
                    x.idx=(i,j)
                    samples.append(x)
        out={}
        for batch in self.batches(samples):
            lp,m=self._forward(batch)
            out.update(zip(map(id,batch),((lp*m).sum(1)/m.sum(1)).tolist()))
        return {x.idx:out[id(x)]-out[id(y)] for x,y in zip(samples[::2],samples[1::2])}

    def restore(self,verify=False):
        st=super().restore(verify)
        if st:
            for name,(params,opt) in self.states.items():
                for par in params.values():
                    if self.steps[name]:
                        v=opt.state[par]
                        assert int(v['step'])==self.steps[name]
                        assert v['exp_avg'].shape==v['exp_avg_sq'].shape==par.shape
        return st
