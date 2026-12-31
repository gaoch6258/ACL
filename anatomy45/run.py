"""Independent fixed-partner paired inference. Never update or write the source checkpoints."""
import sys,os,time,json,random
from pathlib import Path
from collections import Counter
from dataclasses import replace
from unittest.mock import patch
from shared import nr,torch,Runtime,digest,load_pin,sha,seed,stable,read,lean,key,prop,build,signature,from_dict
from target import solve
from design import plan
from field_budget import BANDS
from mask import remove_evidence
bench,full,nd,out=sys.argv[1:]
out=Path(out)
mode='code_o' if bench=='crux' else 'erdos'
sampling='E3' if bench=='crux' else 'standard'
arms=['S','F0','F1']+([] if nd=='-' else ['N0','N1'])
seeds=(4501,4502,4503)
cases=[(s,i) for s in seeds for i in range(16)]
def band(s,i):return BANDS[bench][((s-4501)*16+i)%len(BANDS[bench])]
def frozen(p,n,arm):
    st,m=load_pin(Path(p)/'pins'/('r'+str(n)))
    x=st['meta']
    assert m['round']==n and m['bench']==bench and m['mode']==sampling
    assert (x['arm'],x['size'],x['seeds'],x['delayed'])==(arm,4,[17,18,19],arm=='F4')
    return st,m
def runpath(s,i,tag):return out/str(s)/('%02d'%i)/(tag+'.json')
def hist(memory,s,i):
    rng=random.Random(seed('ap45',s,i,'history'))
    return [memory.refs((mode,band(s,i)),rng) for _ in range(3)]
def clean(t):
    return dict(lean(t),sig=signature(bench,t['obj']))
class Panel(Runtime):
    def __init__(self):
        assert __debug__ and torch.cuda.device_count()==1 and nr.Comm().world==1
        assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['INA_EXPECTED_UUID'][4:].lower()
        w,wm=frozen(full,40,'F4')
        a,am=frozen(full,500,'F4')
        assert wm['zero']==am['zero'] and w['meta']==a['meta']
        self.memory=w['memory']
        cfg=from_dict(w['meta']['config'])
        cfg.policy.model=str(Path(os.environ['INA_MODEL']).resolve())
        assert not cfg.policy.prefix_caching and cfg.policy.role_balance and not cfg.run.eval_limit
        data=Path(os.environ['RSI_NODE_CACHE'])/cfg.env.data_dir
        if bench=='erdos':assert sha(data/'test.jsonl')==w['meta']['erdos_sha256']
        self.env=nr.tasks.create(bench,str(data))
        test=self.env.holdout('test')
        assert len(test)==(800 if bench=='crux' else 296)
        self.blocked={key(self.env.solver_prompt(t)[0]['content']) for t in test}
        pins={'r40':wm['sha256'],'full':am['sha256']}
        self.adapters={'F':a['actors'][0]['adapter']}
        del a
        if nd!='-':
            n,nm=frozen(nd,500,'F4ND')
            assert nm['zero']==am['zero']
            pins['nd']=nm['sha256']
            self.adapters['N']=n['actors'][0]['adapter']
            del n
        self.ident=dict(protocol='anatomy45-v1',bench=bench,arms=arms,pins=pins,seeds=list(seeds),
            tests=digest([t.key for t in test]),code=[sha(Path(x)) for x in (__file__,Path(__file__).with_name('mask.py'))])
        stable(out/'identity.json',self.ident)
        self.comm=nr.Comm()
        self.g=nr.actors(cfg)
        for j,(actor,role) in enumerate(zip(self.g,nr.ROLES,strict=True)):
            actor.role_shares={role:1.}
            state=w['actors'][j]['adapter'] if j else self.adapters['F']
            assert state.keys()==actor.params.keys()
            actor.load_state(state,None)
        del w
        self.pol=nr.BasePolicy(cfg.policy,seed=17,learner=self.g[0])
        be=self.pol.backend
        be.omega_stream=True
        be.stream_tokens=self.env.solver_max_tokens
        be.eos_ids=[151645,151643]
        cap=be.capacity
        assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
        nr.atomic(out/'capacity.json',cap)
        self.router=nr.Router(self.g,self.pol,self.comm)
        self.version=0
        self.publish()
    def task(self,x):
        t=build(self.env,x['obj'],mode)
        assert t['key']==x['key'] and key(t['prompt'][0]['content']) not in self.blocked
        return t
    def sample(self,s,i,who,specs,tag,hide=False):
        self.router.select(who)
        batches=[]
        for j,(refs,draft,src) in enumerate(specs):
            prior=[] if src is None else [dict(src,task=self.task(src)['task'],sig=signature(bench,src['obj']))]
            z=dict(idx=j,i=who,refs=refs,prior=prior,anchors=[dict(t,sig=signature(bench,t['obj'])) for t in refs]+prior,items=[],errors=[])
            if draft:
                z.update(width=1,draft=draft['obj'])
                z['anchors'].append(clean(draft))
            batches.append(z)
        request,build0=prop.request,prop.build
        attempts,stats,reasons=Counter(),Counter(),Counter()
        def draw(p,z,*args):
            k=z['idx']; attempts[k]+=1
            g=request(p,z,*args)
            prompt=remove_evidence(g.prompt) if hide else g.prompt
            stats['prompt_tokens']+=len(p.encode(prompt))
            stats['requests']+=1
            return replace(g,prompt=prompt,sample_seed=seed(s,i,tag,'draw',k,attempts[k]))
        def checked(*args,**kw):
            t=build0(*args,**kw)
            if key(t['prompt'][0]['content']) in self.blocked:
                stats['overlap']+=1
                raise ValueError('holdout overlap')
            return t
        with patch.object(prop,'request',draw),patch.object(prop,'build',checked):
            prop.fill(self.pol,self.env,mode,band(s,i),who,batches,reasons,stats,
                      sampling if who else 'standard',seed(s,i,tag,'mask'))
        assert all(len(b['items'])==b.get('width',4) for b in batches)
        self.pol.backend.check_preemption()
        return [lean(t) for b in batches for t in b['items']],dict(stats=stats,reasons=reasons)

def main():
    x=Panel()
    ident=digest(x.ident)
    def valid(p,tag,s,i):
        z=read(p)
        assert (z['id'],z['tag'],z['seed'],z['index'])==(ident,tag,s,i)
        assert len(z['items'])==12
        return z
    phase={a:0 for a in ['src'+k for k in x.adapters]+arms}
    total=len(phase)*len(cases)
    seconds=0.
    for tag in phase:
        for s,i in cases:
            p=runpath(s,i,tag)
            if p.exists():
                seconds+=valid(p,tag,s,i)['seconds']
                phase[tag]+=1
    def progress(tag):
        done=sum(phase.values())
        rate=done*3600/seconds if seconds else None
        stop=nr.stopping or (out/'HOLD').exists()
        state='paused' if stop else ('done' if tag=='complete' else 'running')
        log=dict(arm='ANATOMY45',bench=bench,done=done,total=total,seconds=seconds,phase=tag,
                 stages=phase,state=state,time=int(time.time()),rate=rate,
                 eta_h=(total-done)/rate if rate else None)
        nr.atomic(out/'progress.json',log)
        print(json.dumps(log),flush=True)
        if stop:raise SystemExit(75)
    progress('ready')
    def save(p,tag,s,i,start,**kw):
        nonlocal seconds
        elapsed=time.monotonic()-start
        nr.atomic(p,dict(id=ident,tag=tag,seed=s,index=i,band=band(s,i),seconds=elapsed,**kw))
        valid(p,tag,s,i)
        phase[tag]+=1
        seconds+=elapsed
        progress(tag)
    for src,adapter in x.adapters.items():
        tag='src'+src
        if phase[tag]==len(cases):continue
        if src!='F':
            x.g[0].load_state(adapter,None)
            x.publish()
        for s,i in cases:
            p=runpath(s,i,tag)
            if p.exists():continue
            start=time.monotonic()
            history=hist(x.memory,s,i)
            items,stats=x.sample(s,i,0,[(h,None,None) for h in history],'source')
            save(p,tag,s,i,start,items=items,stats=stats,history=digest(history))
    records=[]
    for s,i in cases:
        order=plan(s,i)
        history=hist(x.memory,s,i)
        baseline=None
        common={}
        for tag in arms:
            p=runpath(s,i,tag)
            start=time.monotonic()
            if tag=='S':
                if p.exists():
                    drafts=valid(p,tag,s,i)['drafts']
                else:
                    drafts,ds=x.sample(s,i,1,[(h,None,None) for h in history],'draft')
                    rng=random.Random(seed('ap45',s,i,'order'))
                    drafts=sum([rng.sample(drafts[k:k+4],4) for k in range(0,12,4)],[])
            if tag!='S' and tag[0] not in common:
                src='src'+tag[0]
                z=valid(runpath(s,i,src),src,s,i)
                assert z['history']==digest(history)
                raw=z['items']
                if p.exists():b=valid(p,tag,s,i)['attempts']
                else:b,_=solve(x,1,raw,(s,i,'B'))
                common[tag[0]]=[dict(t,**v) for t,v in zip(raw,b,strict=True)]
            inputs=common.get(tag[0])
            keys=dict(order=digest(order),draft_hash=digest(drafts),input_hash=digest(inputs),history=digest(history))
            if not p.exists():
                specs=[(history[j//4],drafts[j],None if inputs is None else inputs[r]) for j,_,r in order]
                items,stats=x.sample(s,i,1,specs,'edit',tag.endswith('0'))
                score,_=solve(x,2,items,(s,i,'C'))
                extra=dict(drafts=drafts,draft_stats=ds) if tag=='S' else dict(attempts=b)
                save(p,tag,s,i,start,items=items,stats=stats,score=score,layout=order,**keys,**extra)
            z=valid(p,tag,s,i)
            assert all(z[k]==v for k,v in keys.items()) and len(z['score'])==12
            q=sum(v['q16'] for v in z['score'])/192
            if tag=='S':baseline=q
            records.append(dict(seed=s,index=i,arm=tag,band=band(s,i),q=q,delta=q-baseline,
              mixed=sum(0<v['hits']<8 for v in z['score']),cut=sum(v['truncated'] for v in z['score']),
              copies=sum(bool(t['copy']) for t in z['items']),fallback=sum(t['attempt']>=2 for t in z['items'])))
        nr.atomic(out/'summary.json',dict(id=ident,rows=records))
    assert sum(phase.values())==total
    stable(out/'DONE',dict(id=ident,records=digest(records),total=total))
    progress('complete')
    x.pol.close()
if __name__=='__main__':main()
