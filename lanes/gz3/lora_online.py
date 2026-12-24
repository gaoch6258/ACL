"""Group B generation and scoring, using the same PEFT learner as Direct."""
import json
import math
import os
import shutil
from collections import Counter
from copy import deepcopy

import torch
from rsi.core.comm import Solo
from rsi.core.config import PolicyConfig
from rsi.policy.learner import Learner, TrainSample
from optimizer import write_shard
from runtime import MODEL, OUT, save

CFG = PolicyConfig(model=MODEL, updates_per_round=4,
                   train_token_budget=int(os.environ.get('TRAIN_TOKENS', 4096)))
OPTIONS = dict(finetune='lora', base=('Qwen3-'+os.environ['GB_Q23']+'B-Base' if 'GB_Q23' in os.environ else 'Qwen2.5-3B-Instruct'), lr=CFG.lr, kl=CFG.kl_coef,
               rank=CFG.lora_rank, alpha=CFG.lora_alpha, targets=CFG.lora_targets,
               dropout=0, grad_clip=CFG.grad_clip, role_balance=CFG.role_balance,
               updates_per_round=CFG.updates_per_round, weight_decay=0)


def split_rows(rows):
    # Keep each Solver G=8 intact. Baselines without Direct's trees use the
    # final problem order. Never recompute group advantages after splitting.
    parts = [[] for _ in range(CFG.updates_per_round)]
    counters = Counter()
    for x in rows:
        role = x['role'].split('-')[0]
        i = counters[role]
        counters[role] += 1
        parts[(i//8 if role == 'solver' else i) % len(parts)].append(x)
    assert counters['solver'] % 8 == 0
    return parts


class Online(Learner):
    def __init__(self, engine, dual):
        self.e = engine
        self.local = torch.cuda.get_device_properties(0).total_memory < 35*2**30
        self.HEAD_CHUNK = 256 if self.local else 512
        super().__init__(CFG, load_on_gpu=os.getenv('GB_Q23')=='8')
        self.comm = Solo()
        self.roles = {'solver': 'default'}
        self.states = {'solver': (self.params, self.opt)}
        if dual:
            self.roles['proposer'] = 'challenger'
            self.model.add_adapter('challenger', deepcopy(self.model.peft_config['default']))
            self.model.set_adapter('challenger')
            params = {k: p for k,p in self.model.named_parameters() if p.requires_grad}
            for v in params.values():
                v.data = v.data.float()
            self.states['proposer'] = (params, torch.optim.AdamW(params.values(), lr=CFG.lr, weight_decay=0))
        self.steps = dict.fromkeys(self.roles, 0)
        self.layers = [(n, m) for n,m in self.model.base_model.model.named_modules() if hasattr(m,'lora_A')]
        assert len(self.layers) == self.model.config.num_hidden_layers * 4
        for r,(params,_) in self.states.items():
            assert len(params)==2*len(self.layers) and all('lora_' in k and p.dtype == torch.float32 for k,p in params.items())
            print('LORA', r, sum(p.numel() for p in params.values()), OPTIONS)
        self.select('solver')
        if 'GB_Q23' in os.environ:
            for src,dst in zip(self._body.layers,self.e.net.model.layers):
                for name in ('q_norm','k_norm'):
                    assert torch.equal(getattr(src.self_attn,name).weight,getattr(dst.self_attn,name).weight)
            assert self.model.config.head_dim==128 and self.model.config.rms_norm_eps==1e-6
        self.e.label = 'solver-0'

    def select(self, r):
        self.model.set_adapter(self.roles[r])
        self.params, self.opt = self.states[r]
        assert set(self.params) == {k for k,p in self.model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def serve(self, r='solver'):
        name = 'base' if r=='base' else f'{r}-{self.steps[r]}'
        if name == self.e.label:
            return
        def weights():
            for n,m in self.layers:
                w = m.base_layer.weight
                if r != 'base':
                    w = (w.float() + m.get_delta_weight(self.roles[r])).to(w.dtype)
                yield n+'.weight', w
        # vLLM packs q/k/v. Reuse its normal weight loader for the four projections.
        self.e.net.load_weights(weights())
        src = self._body.layers[0].self_attn
        dst = self.e.net.model.layers[0].self_attn
        def merged(m):
            w = m.base_layer.weight
            return w if r == 'base' else (w.float()+m.get_delta_weight(self.roles[r])).to(w.dtype)
        assert torch.equal(dst.o_proj.weight, merged(src.o_proj))
        assert torch.equal(dst.qkv_proj.weight, torch.cat([merged(getattr(src,n)) for n in CFG.lora_targets[:3]]))
        self.e.label = name

    @torch.no_grad()
    def probe_logp(self, pairs):
        self.select('solver')
        self.model.eval()
        rows = [TrainSample(self.tokenizer.encode(p,add_special_tokens=False),
                            self.tokenizer.encode(a,add_special_tokens=False),1,1) for p,a in pairs]
        res = {}
        for batch in self.batches(rows):
            lp,mask = self._forward(batch)
            res.update(zip(map(id,batch), ((lp*mask).sum(1)/mask.sum(1)).tolist()))
        return [res[id(s)] for s in rows]

    def train(self, r, rows):
        self.select(r)
        stats = dict(live=0, grad=0., kl=0., batches=0, norms=[])
        tokens = 0
        for part in split_rows(rows):
            counts = Counter(x['role'] for x in part)
            live = [TrainSample(self.tokenizer.encode(x['prompt'],add_special_tokens=False),
                                x['ids'],x['adv'],1/(len(counts)*counts[x['role']]),
                                role=x['role'].split('-')[0]) for x in part if x['ids'] and x['adv']]
            if not live:
                continue
            info = self.accumulate(live)
            norm = self.step(self.comm)
            if not all(map(math.isfinite,[norm, info['kl'], *self.last_role_norms.values()])):
                raise FloatingPointError(r)
            self.steps[r] += int(norm>0)
            stats['grad'] = max(stats['grad'],norm)
            stats['norms'].append(dict(self.last_role_norms))
            stats['batches'] += sum(v['batches'] for v in info['roles'].values())
            stats['live'] += len(live)
            stats['kl'] += info['kl']
            tokens += info['tokens']
        stats['kl'] /= max(tokens,1)
        return stats

    @torch.no_grad()
    def snapshot(self,meta):
        import archive_ko
        archive_ko.snapshot(self,meta,OUT/'ckpt')

    @torch.no_grad()
    def _snapshot_local(self,meta,root):
        dest = root/('round-%06d'%meta['step'])
        if dest.exists() and json.loads((root/'latest.json').read_text())==dest.name:
            return
        tmp = dest.with_suffix('.partial')
        tmp.mkdir(parents=True,exist_ok=True)
        sizes = {}
        for r,(params,opt) in self.states.items():
            p = tmp/(r+'.pt')
            tensors = {k:v.detach().cpu() for k,v in params.items()}
            if not all(torch.isfinite(t).all() for t in tensors.values()):
                raise FloatingPointError(r)
            write_shard(p,dict(adapter=tensors, optimizer=opt.state_dict()))
            sizes[p.name] = p.stat().st_size
        save(tmp/'meta.json',dict(config=meta, steps=self.steps, sizes=sizes, options=OPTIONS))
        os.replace(tmp,dest)
        save(root/'latest.json',dest.name)
        for old in root.glob('round-??????'):
            if old.name < dest.name:
                shutil.rmtree(old)
        print('SNAPSHOT',dest.name,self.steps)

    @torch.no_grad()
    def restore(self, verify=False):
        import archive_ko
        archive_ko.drain()
        root = OUT/'ckpt'
        if not (root/'latest.json').exists():
            return
        d = root/json.loads((root/'latest.json').read_text())
        rec = json.loads((d/'meta.json').read_text())
        assert rec['options']==OPTIONS and rec['steps'].keys()==self.steps.keys()
        for r,(params,opt) in self.states.items():
            p = d/(r+'.pt')
            assert p.stat().st_size==rec['sizes'][p.name]
            data = torch.load(p,weights_only=True,map_location='cpu')
            assert data['adapter'].keys()==params.keys()
            if verify:
                assert all(torch.equal(v.cpu(),data['adapter'][k]) for k,v in params.items())
                assert len(data['optimizer']['state']) == len(opt.state)
            else:
                self.select(r)
                self.load_state(data['adapter'],data['optimizer'])
        self.steps = rec['steps']
        self.e.label = None
        self.select('solver')
        self.serve()
        print('RESTORED', d.name,self.steps,verify)
        return rec['config']
