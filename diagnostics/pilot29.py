"""Frozen CRUX pilot. Only the diagnostic directory is writable. No optimizer steps."""
import os,sys,time,json,random,hashlib
from dataclasses import replace
from collections import Counter
from statistics import mean
from pathlib import Path
from unittest.mock import patch
from diagnostics.paired import load_pin,digest
from rsi.train.local_ckpt import sha
from rsi.policy.policy import Gen
from rsi.envs.base import last_tag
from set_credit import quality
from set_env import build,signature
import scale_proposals as prop
BANDS="LSWD"
PINS={"P1":200,"P2":40}
def seed(*key):
    return int(digest(key)[:12],16)%2000000000
def read(p):
    return json.loads(p.read_bytes())
def paired(ts):
    pairs=[];remain=[]
    for x in ts:
        pools=[(abs(x["length"]-y["length"]),j) for j,y in enumerate(remain)
               if x["hits"]==y["hits"] and abs(len(x["obj"]["ops"])-len(y["obj"]["ops"]))<=1
               and abs(x["length"]-y["length"])<=.15*max(x["length"],y["length"])]
        if not pools:remain.append(x);continue
        _,j=min(pools)
        pairs.append([remain.pop(j),x])
    return pairs
def lean(t):
    return {k:t[k] for k in ('obj','key','attempt','copy','length','hits','experience','cut','tokens','seed','q','invalid') if k in t}
def anchor(t):
    return dict(t,sig=signature('crux',t['obj']))
def promptkey(x):return digest(''.join(x.split()))
def skeleton(t):return digest([op[0] if isinstance(op,list) else op.split('(')[0] for op in t['obj']['ops']])
def stats(rows):
    import numpy as np
    rng=np.random.default_rng(29017)
    def aggregate(z):
        return dict(n=len(z),delta=mean(x['delta'] for x in z),high=mean(x['high'] for x in z),
            low=mean(x['low'] for x in z),win=mean(.5 if x['delta']==0 else float(x['delta']>0) for x in z),
            replay=mean(x['repeat'] for x in z),sd=float(np.std([x['delta'] for x in z],ddof=1)) if len(z)>1 else None)
    per={};boot=[];perm=[]
    for band in BANDS:
        z=[r for r in rows if r['band']==band]
        if not z:continue
        per[band]=aggregate(z)
        v=np.array([r['delta'] for r in z])
        boot.append(rng.choice(v,(10000,len(z))).mean(1))
        perm.append((rng.choice([-1,1],(10000,len(z)))*v).mean(1))
    if len(per)!=4:return dict(bands=per,complete=False)
    ans={k:mean(d[k] for d in per.values()) for k in ['delta','win','high','low','replay']}
    return dict(bands=per,macro=ans,ci95=np.percentile(np.mean(boot,0),[2.5,97.5]).tolist(),
                p=(1+int((abs(np.mean(perm,0))>=abs(ans['delta'])-1e-12).sum()))/10001)
class Panel:
    def __init__(self,role,env,policy,select,memory,blocked):
        self.role,self.env,self.pol,self.select,self.mem,self.blocked=role,env,policy,select,memory,blocked
        self.stats=Counter()
    def refs(self,b,key):
        return self.mem.refs(('code_o',b),random.Random(seed(self.role,key,'refs')))
    def fill(self,b,agent,specs,key):
        # One native E3 mask per microbatch. Each row has its own deterministic draw stream.
        self.select(agent)
        batches=[]
        for i,(refs,draft,prior) in enumerate(specs):
            ps=[anchor(prior)] if prior else []
            z=dict(idx=i,refs=refs,prior=ps,items=[],errors=[],anchors=[anchor(x) for x in refs]+ps)
            if draft:z.update(draft=draft['obj'],width=1);z['anchors'].append(anchor(draft))
            batches.append(z)
        attempts=Counter();request=prop.request
        def seeded(p,z,*a):
            g=request(p,z,*a);k=z['idx'];attempts[k]+=1
            return replace(g,sample_seed=seed(self.role,key,k,attempts[k]))
        with patch.object(prop,'request',seeded):
            prop.fill(self.pol,self.env,'code_o',b,agent,batches,Counter(),self.stats,
                      'E3' if agent else 'standard',seed(self.role,key,'mask'))
        out=[]
        for z in batches:
            items=[]
            for t in z['items']:
                if promptkey(t['prompt'][0]['content']) in self.blocked:
                    self.stats['test_overlap']+=1;continue
                t['length']=len(self.pol.encode(self.pol.render(t['prompt'])))
                items.append(lean(t))
            out.append(items)
        return out
    def solve(self,who,items,key):
        self.select(who);jobs=[];tasks=[];idx=[]
        for j,t in enumerate(items):
            if t.get('invalid'):continue
            o=build(self.env,t['obj'],'code_o')
            assert t['key']==o['key']
            g=Gen(self.pol.render(o['prompt']),8,self.env.solver_max_tokens,sample_seed=seed(self.role,key,j,'solve'))
            jobs.append(g);tasks.append(o['task']);idx.append(j)
        results=list(self.pol.generate(jobs)) if jobs else []
        assert len(results)==len(jobs)
        for j,g,q,out in zip(idx,jobs,tasks,results):
            assert len(out)==8
            c=Counter();h=0
            for _,s,_ in out:
                try:v=bool(self.env.grade(q,s).correct)
                except (ValueError,KeyError,TypeError,OverflowError,RecursionError):v=False
                h+=v
                text=last_tag(s) or (s.strip().splitlines() or [''])[-1]
                c[text[:64].replace('<','[').replace('>',']'),v]+=1
            items[j].update(hits=h,q=quality(h),seed=g.sample_seed,experience=[[a,v,n] for (a,v),n in c.most_common()],
                            cut=sum(int(z[2]) for z in out),tokens=sum(len(z[0]) for z in out))
        self.pol.backend.check_preemption()
    def pool(self,b,agent,key,n):
        specs=[(self.refs(b,(key,j)),None,None) for j in range(n)]
        return [t for items in self.fill(b,agent,specs,key) for t in items]
    def draft(self,b,unique,key):
        result=[];shapes=set()
        for j in range(12):
            for t in self.pool(b,1,(key,'draft',j),3):
                if t['key'] in unique or skeleton(t) in shapes:continue
                unique.add(t['key']);result.append(t)
                if len(result)<=4:shapes.add(skeleton(t))
                if len(result)==8:return result
        raise RuntimeError('Not enough non-overlapping drafts')
    def score(self,b,panels,stage,key):
        specs=[];tags=[]
        for i,z in enumerate(panels):
            for j in (range(4) if stage=='discovery' else range(4,8)):
                refs=self.refs(b,(key,i,j))
                channels=[None,*z['pair']]
                if stage=='validation':channels+=z['audit']
                for a,x in enumerate(channels):
                    specs.append((refs,z['drafts'][j],x));tags.append((i,j,a))
        order=list(range(len(tags)));random.Random(seed(key,stage)).shuffle(order)
        out=self.fill(b,1,[specs[i] for i in order],(key,stage,'rewrite'))
        items=[row[0] if row else dict(invalid=True,q=0.) for row in out]
        self.solve(2,items,(key,stage))
        maps=[{} for _ in panels]
        for a,t in zip(order,items):
            i,j,c=tags[a];maps[i].setdefault(str(j),{})[str(c)]=t
        return maps
def gain(rows,i):
    return mean(m[str(i)]['q']-m['0']['q'] for m in rows.values())
def label(rows,key):
    x,y=gain(rows,1),gain(rows,2)
    return (1+seed(key,'tie')%2 if x==y else 1 if x>y else 2)
def report_pair(b,which,rows):
    h,l=which,3-which
    return dict(band=b,high=gain(rows,h),low=gain(rows,l),delta=gain(rows,h)-gain(rows,l),
                repeat=gain(rows,h+2)-gain(rows,l+2))
def run(panel,root,save,report,stop,cal=8,main=32):
    used=set();scores=[];elapsed=0.;done=0
    # All identities and phases are immutable after commit. Resume never redraws a sealed split.
    for stage,n in [('calibration',cal),('formal',main)]:
        stage_rows=[]
        for b in BANDS:
            pool=[];pairs=[];d=root/stage/b
            for batch in range((n+1)//2):
                file=d/f'pool{batch}.json'
                if not file.exists():
                    report(stage+'-matching',done,elapsed)
                    start=time.monotonic()
                    candidates=panel.pool(b,0,(stage,b,'origin',batch),8)
                    unique={t['key']:t for t in candidates if t['key'] not in used}
                    fresh=list(unique.values())
                    panel.solve(1,fresh,(stage,b,'origsolve',batch))
                    save(file,dict(items=fresh,sec=time.monotonic()-start,counts=dict(panel.stats)))
                rec=read(file);elapsed+=rec['sec']
                for t in rec['items']:
                    assert t['key'] not in used;used.add(t['key']);pool.append(t)
                pairs=paired(pool)[:n]
                if len(pairs)==n:break
                if stop():raise InterruptedError()
            save(d/'counts.json',dict(eligible=len(pool),matched=len(pairs),target=n))
            for pos in range(0,len(pairs),2):
                key=(stage,b,pos);part=d/str(pos)
                discovery=part/'discovery.json';valid=part/'validation.json'
                if not discovery.exists():
                    report(stage+'-discovery',done,elapsed)
                    start=time.monotonic();panels=[];taken=used.copy()
                    for j,pair in enumerate(pairs[pos:pos+2]):
                        drafts=panel.draft(b,taken,(key,j))
                        panels.append(dict(pair=pair,drafts=drafts,audit=[x.copy() for x in pair]))
                    panel.solve(1,[x for z in panels for x in z['audit']],(key,'audit'))
                    dm=panel.score(b,panels,'discovery',key)
                    for i,z in enumerate(panels):
                        z.update(discovery=dm[i],winner=label(dm[i],(key,i)))
                    save(discovery,dict(panels=panels,sec=time.monotonic()-start,counts=dict(panel.stats)))
                r=read(discovery);panels=r['panels'];elapsed+=r['sec']
                assert [z['pair'] for z in panels]==pairs[pos:pos+2]
                for i,z in enumerate(panels):
                    assert label(z['discovery'],(key,i))==z['winner']
                    assert not set(map(skeleton,z['drafts'][:4]))&set(map(skeleton,z['drafts'][4:]))
                    for t in z['drafts']:
                        assert t['key'] not in used;used.add(t['key'])
                if not valid.exists():
                    report(stage+'-validation',done,elapsed)
                    start=time.monotonic()
                    vm=panel.score(b,panels,'validation',key)
                    save(valid,dict(heldout=vm,sealed=sha(discovery),sec=time.monotonic()-start,counts=dict(panel.stats)))
                result=read(valid);assert result['sealed']==sha(discovery)
                elapsed+=result['sec']
                for z,vm in zip(panels,result['heldout'],strict=True):
                    assert len(vm)==4 and all(set(m)==set('01234') for m in vm.values())
                    stage_rows.append(report_pair(b,z['winner'],vm));done+=1
                if stop():raise InterruptedError()
        save(root/(stage+'.json'),dict(n=len(stage_rows),metrics=stats(stage_rows),rows=stage_rows))
        scores.append(len(stage_rows))
        if len(stage_rows)!=n*4:raise RuntimeError('insufficient matches at pre-specified candidate cap; partial results saved')
    return done,elapsed,scores

def main(formal,out,role):
    import native_run as nr,torch
    from rsi.core.config import from_dict
    assert __debug__ and os.environ['VLLM_USE_V1']=='0' and os.environ['INA_NATIVE']=='1'
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').lower()==os.environ['INA_EXPECTED_UUID'][4:].lower()
    root=out/role;progress=root/'progress.json';pin=formal/'pins'/f'r{PINS[role]}'
    assert not root.is_relative_to(formal)
    prev=read(progress) if progress.exists() else {}
    def report(phase,done=0,seconds=0.,state='running',**kw):
        if done<prev.get('done',0):done=prev['done'];seconds=prev['seconds']
        nr.atomic(progress,dict(state=state,arm=role,phase=phase,total=160,done=done,pairs=max(0,done-32),eval_pre=0,time=int(time.time()),seconds=seconds,
              rate=round(done*3600/seconds,3) if done and seconds else 0,**kw))
    if (root/'complete.json').exists():return
    report('loading',state='loading')
    try:
        base,p=load_pin(pin);meta=base['meta']
        assert (p['arm'],p['round'],p['mode'],p['bench'],meta['size'],meta['delayed'])==('F4ND',PINS[role],'E3','crux',4,False)
        run_id=dict(pin=p['sha256'],script=sha(Path(__file__)),role=role,round=p['round'])
        if (root/'identity.json').exists():assert read(root/'identity.json')==run_id
        nr.atomic(root/'identity.json',run_id)
        cfg=from_dict(meta['config']);cache=Path(os.environ['RSI_NODE_CACHE'])
        cfg.policy.model=str((cache/'models'/'Qwen3-4B-Base').resolve())
        assert cfg.policy.prefix_caching is False
        e=nr.tasks.create('crux',str(cache/cfg.env.data_dir))
        blocked={promptkey(e.solver_prompt(t)[0]['content']) for t in e.holdout('test')}
        assert blocked
        comm=nr.Comm();group=nr.actors(cfg)
        for j,g in enumerate(group):g.load_state(base['actors'][j]['adapter'],None)
        pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
        pol.backend.omega_stream=False;pol.backend.eos_ids=[151645,151643]
        cap=pol.backend.capacity
        assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
        nr.atomic(root/'capacity.json',cap)
        router=nr.Router(group,pol,comm);router.publish(1)
        panel=Panel(role,e,pol,router.select,base['memory'],blocked)
        done,elapsed,sizes=run(panel,root,nr.atomic,report,lambda:nr.stopping)
        assert pol.backend.check_preemption()==0
        report('complete',done,elapsed,'done',pairs_actual=sizes[1],shortfall=160-done)
        nr.atomic(root/'complete.json',read(progress))
    except BaseException as exc:
        old=read(progress);old.update(state='failed',error=type(exc).__name__,time=int(time.time()))
        if 'preemption' in str(exc).lower():old['eval_pre']=1
        nr.atomic(progress,old);raise
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
