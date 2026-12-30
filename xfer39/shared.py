"""Use the matching original training checkout for model code, including Octo's tokenizer."""
import json, os, random, time
from pathlib import Path
from collections import Counter
from dataclasses import replace
from unittest.mock import patch
import native_run as nr
import torch
from diagnostics.paired import digest, load_pin
from rsi.core.config import from_dict
from rsi.train.local_ckpt import sha
import scale_proposals as prop
from set_env import build, signature

SEEDS=(3901,3902,3903)
SOURCES=('q4','nd','q8','o3')
SIZES={'nd':4,'q4':4,'q8':8,'o3':3}
def read(p):return json.loads(p.read_bytes())
def seed(*key):return int(digest(['XFER39',key])[:15],16)%2000000000
def key(x):return digest(''.join(x.split()))
def band(i):return 'LSWD'[i%4]
def path(d,s,i):return d/str(s)/f'b{i:03}.json'
def stable(p,obj):
    if p.exists(): assert read(p)==obj,p
    else:nr.atomic(p,obj)
def refs(memory,s,i):
    rng=random.Random(seed('history',s,i))
    return [memory.refs(('code_o',band(i)),rng) for _ in range(3)]
def lean(t):return {k:t[k] for k in ('key','obj','attempt','copy')}
def anchor(t):return dict(t,sig=signature('crux',t['obj']))
def progress(out,state,n,total,seconds,**fields):
    rate=n*3600/seconds if seconds>0 else 0
    x=dict(arm='XFER39',bench='crux',job=out.name,state=state,done=n,total=total,
           seconds=seconds,rate=rate,eta_h=(total-n)*3600/rate if rate else None,
           time=int(time.time()),pre=0,eval_pre=0,**fields)
    nr.atomic(out/'progress.json',x)
    print('XFER39',json.dumps(x),flush=True)
    if nr.stopping and state not in ('done','paused'):
        nr.atomic(out/'progress.json',dict(x,state='paused'))
        raise SystemExit(75)

class Runtime:
    def __init__(self,label,formal,out,target=False,stage=500):
        assert __debug__ and torch.cuda.device_count()==1 and nr.Comm().world==1
        assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['INA_EXPECTED_UUID'][4:].lower()
        self.cache=Path(os.environ['RSI_NODE_CACHE'])
        self.label=label
        assert stage==500 or (label=='nd' and stage in (40,200,400) and not target)
        state,p=load_pin(formal/f'pins/r{stage}')
        m=state['meta']
        assert (m['arm'],m['size'],m['delayed'],p['round'],p['bench'],p['mode'],m['seeds'])==(
            'F4ND' if label=='nd' else 'F4',SIZES[label],label!='nd',stage,'crux','E3',[17,18,19])
        pins={str(stage):p['sha256']}
        if stage!=500:
            self.start=state['actors'][2]
            assert self.start['optimizer']['state']
        self.memory=state['memory']
        cfg=from_dict(m['config'])
        cfg.policy.model=str(Path(os.environ['INA_MODEL']).resolve())
        assert not cfg.policy.prefix_caching and cfg.policy.role_balance and not cfg.run.eval_limit
        self.env=nr.tasks.create('crux',str(self.cache/cfg.env.data_dir))
        test=self.env.holdout('test')
        assert len(test)==800
        self.blocked={key(self.env.solver_prompt(t)[0]['content']) for t in test}
        self.comm=nr.Comm()
        self.g=nr.actors(cfg)
        for a,role in zip(self.g,nr.ROLES,strict=True):a.role_shares={role:1.}
        if target:
            assert label!='nd'
            warm,w=load_pin(formal/'pins/r40')
            assert w['round']==40 and w['zero']==p['zero'] and warm['meta']==m
            pins['40']=w['sha256']
            self.start=warm['actors'][2]
            assert self.start['optimizer']['state']
            state['actors'][2]=self.start
            del warm
        for a,x in zip(self.g,state['actors'],strict=True):
            assert x['adapter'].keys()==a.params.keys()
            a.load_state(x['adapter'],None)
        self.ident=dict(label=label,pins=pins,tests=digest([t.key for t in test]),protocol='xfer39-v1',
                        shared=sha(Path(__file__)),seeds=list(SEEDS))
        stable(out/'identity.json',self.ident)
        del state
        self.pol=nr.BasePolicy(cfg.policy,seed=17,learner=self.g[0])
        be=self.pol.backend
        be.omega_stream=True
        be.stream_tokens=self.env.solver_max_tokens
        be.eos_ids=[128001] if label=='o3' else [151645,151643]
        cap=be.capacity
        assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
        nr.atomic(out/'capacity.json',cap)
        self.router=nr.Router(self.g,self.pol,self.comm)
        self.version=0
        self.publish()
    def publish(self):
        self.version+=1
        self.router.publish(self.version)
    def task(self,x):
        t=build(self.env,x['obj'],'code_o')
        assert t['key']==x['key'] and key(t['prompt'][0]['content']) not in self.blocked
        return t
    def fill(self,i,who,specs,tag):
        self.router.select(who)
        batches=[]
        for idx,(hist,draft,source) in enumerate(specs):
            prior=[anchor(source)] if source else []
            z=dict(idx=idx,i=who,refs=hist,prior=prior,anchors=[anchor(t) for t in hist]+prior,items=[],errors=[])
            if draft:
                z.update(width=1,draft=draft['obj'])
                z['anchors'].append(anchor(draft))
            batches.append(z)
        # Reject exact held-out prompts during candidate generation, before any solve.
        request,build0=prop.request,prop.build
        attempts,stats=Counter(),Counter()
        def draw(p,z,*args):
            n=z['idx']; attempts[n]+=1
            return replace(request(p,z,*args),sample_seed=seed(tag,'draw',n,attempts[n]))
        def checked(*args,**kw):
            t=build0(*args,**kw)
            if key(t['prompt'][0]['content']) in self.blocked:
                stats['overlap']+=1
                raise ValueError('holdout overlap')
            return t
        with patch.object(prop,'request',draw),patch.object(prop,'build',checked):
            prop.fill(self.pol,self.env,'code_o',band(i),who,batches,Counter(),stats,
                      'E3' if who else 'standard',seed(tag,'mask'))
        assert all(len(b['items'])==b.get('width',4) for b in batches)
        self.pol.backend.check_preemption()
        return [lean(t) for b in batches for t in b['items']],dict(stats)
