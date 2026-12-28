"""Frozen C40, reference memory and drafts. No update, no training-directory writes."""
import os,time,sys,json,fcntl
from pathlib import Path
from unittest.mock import patch
from diagnostics.inspiration import Tape,block,nc,load_pin,from_dict,digest,sha
TIMES=(0,25,40,50,76,80,100,150,200,250,300,350,400,450,500)
STUDY={40:(40,76,80,200,350,500),80:(40,76,80,200),200:(80,200,350),350:(200,350,500),500:(350,500)}
def cells(role):
    if role=='XPLAY':
        return sorted([(a,i,b,j) for j,ts in STUDY.items() for b in ('F4','F4ND')
                 if b!='F4' or j!=40 for i in ts for a in ('F4','F4ND')],
                 key=lambda x:(max(x[1],x[3]),x[3],x[2],x[1],x[0]))
    return [('F4' if role=='TIME' else 'F4ND',i,'F4',40) for i in TIMES]
def read(p):return json.loads(p.read_bytes())
class Split(Tape):
    section=None
    def __init__(self,sources):
        super().__init__(full=sources)
        self.data.update(origin=[],draft=[])
    @property
    def lane(self):return self.section or super().lane

def scored(run,sources):
    tape=Split(sources)
    z=run(tape)
    assert all(tape.data.values())
    assert digest(run(Split(tape.data)))==digest(z),'scoring drift'
    z.update(scoring_verified=True,fixed_tape=digest(tape.data['control']),
             origin_tape=digest(tape.data['origin']),draft_tape=digest(tape.data['draft']))
    return z,tape.data

def main(f,nd,store,role):
    import torch,native_run as nr
    assert __debug__ and os.environ['INA_NATIVE']=='1' and os.environ['VLLM_USE_V1']=='0'
    assert torch.cuda.device_count()==1 and os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')==str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    paths={'F4':f,'F4ND':nd}
    out=store/role
    assert all(not store.is_relative_to(d) for d in paths.values())
    ref=store/'panels'
    ref.mkdir(exist_ok=True)
    plan=cells(role)
    total=len(plan)*16
    def pin(a,i):return paths[a]/'pins'/f'r{i}'
    def get(a,i):
        s,p=load_pin(pin(a,i))
        assert (p['arm'],p['round'],p['mode'],p['bench'],s['meta']['size'])==(a,i,'E3','crux',4)
        assert s['meta']['delayed']==(a=='F4')
        return s,p['sha256']
    def folder(cell):return out/('%s-r%d_%s-r%d'%cell)
    def src(a,i,r):return ref/f'{a}-{i}-{r}.json'
    def ready(cell):
        a,i,b,j=cell
        if not all((pin(u,v)/'READY.json').is_file() for u,v in [(a,i),(b,j)]):return False
        if role=='XPLAY' and not all(src(a,i,r).exists() for r in range(110001,110017)):return False
        return True
    def completed(cell):return (folder(cell)/'DONE').exists()
    progress=out/'progress.json'
    prev=read(progress) if progress.exists() else {}
    done=sum(sum((folder(c)/f'{r}.json').exists() for r in range(110001,110017)) for c in plan)
    assert done>=prev.get('done',0)
    elapsed=prev.get('seconds',0.)
    def report(state,**extra):
        nr.atomic(progress,dict(done=done,total=total,time=int(time.time()),state=state,eval_pre=0,
            seconds=elapsed,rate=round(done*3600/elapsed,3) if done>=2 and elapsed else 0,**extra))
    if not any(not completed(c) and ready(c) for c in plan):
        if done==total:
            assert all(map(completed,plan))
            report('done');nr.atomic(out/'complete.json',read(progress));return
        report('waiting_pin');sys.exit(75)
    report('loading')
    base,basehash=get('F4',40)
    cfg=from_dict(base['meta']['config'])
    cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg.policy.model=str((cache/'models'/'Qwen3-4B-Base').resolve())
    assert cfg.policy.prefix_caching is False
    e=nr.tasks.create('crux',str(cache/cfg.env.data_dir))
    comm=nr.Comm()
    group=nr.actors(cfg)
    for i,g in enumerate(group):g.load_state(base['actors'][i]['adapter'],None)
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    pol.backend.omega_stream=False
    pol.backend.eos_ids=[151645,151643]
    cap=pol.backend.capacity
    assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
    router=nr.Router(group,pol,comm)
    script=digest([sha(Path(__file__)),sha(Path(__file__).with_name('inspiration.py'))])
    original=nc.cycle
    def paired(*args):
        assert args[-1]=='H1'
        return original(*args[:-1],'F4')
    version=0
    partner=('F4',40)
    bsha=basehash
    def protocol(s):
        m=s['meta']
        return {k:(dict(v,name='crux') if k=='config' else v) for k,v in m.items() if k not in ('arm','delayed')}
    with patch.object(nc,'cycle',paired):
        while True:
            c=next((x for x in plan if not completed(x) and ready(x)),None)
            if not c:break
            a,i,b,j=c
            if partner!=(b,j):
                st,bsha=get(b,j)
                assert protocol(st)==protocol(base)
                group[1].load_state(st['actors'][1]['adapter'],None)
                partner=(b,j)
                del st
            s,asha=get(a,i)
            assert protocol(s)==protocol(base)
            if i==76:
                checkpoint,_=get(a,40)
                assert checkpoint['digests'][1]==s['digests'][1], 'B changed while frozen'
                del checkpoint
            group[0].load_state(s['actors'][0]['adapter'],None)
            initial=s['digests'][0]
            del s
            version+=1
            router.publish(version)
            d=folder(c)
            meta=dict(cell=c,script=script,A=asha,B=bsha,C=basehash)
            if (d/'meta.json').exists():assert digest(read(d/'meta.json'))==digest(meta)
            else:nr.atomic(d/'meta.json',meta)
            ids=list(range(110001,110017))
            if role=='TIMEND':ids=ids[8:]+ids[:8]
            for r in ids:
                dest=d/f'{r}.json'
                if dest.exists():
                    old=read(dest)
                    assert old['block']==r and old['scoring_verified']
                    continue
                start=time.monotonic()
                report('running',cell=c)
                def run(t):
                    z=block(pol,e,comm,router.select,base['memory'],r,t)
                    assert pol.backend.check_preemption()==0
                    return z
                key=[script,basehash,r]
                common=ref/f'common-{r}.json'
                ctrl=ref/f'ctrl-{b}-{j}-{r}.json'
                origin=src(a,i,r)
                with (ref/f'{r}.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    sources={}
                    if common.exists():
                        prev=read(common)
                        assert prev['key']==key
                        sources['draft']=prev['draft']
                        if i==0:
                            assert prev['initial']==initial
                            sources=prev['full']
                    else:assert i==0 and j==40
                    if ctrl.exists():
                        cc=read(ctrl)
                        assert cc['B']==bsha and cc['key']==key
                        sources['control']=cc['tape']
                    if role=='XPLAY':
                        orig=read(origin)
                        assert orig['key']==key and orig['A']==asha
                        sources['origin']=orig['tape']
                    z,t=scored(run,sources)
                    if not common.exists():
                        nr.atomic(common,dict(key=key,draft=t['draft'],initial=initial,full=t))
                    if ctrl.exists():assert z['control']==cc['control']
                    else:nr.atomic(ctrl,dict(B=bsha,key=key,tape=t['control'],control=z['control']))
                    if role!='XPLAY':nr.atomic(origin,dict(A=asha,key=key,tape=t['origin']))
                    nr.atomic(dest,z)
                done+=1
                elapsed+=time.monotonic()-start
                report('running',cell=c)
                print('CROSS',c,r,done,total,flush=True)
            nr.atomic(d/'DONE',meta)
    pol.close()
    if done<total:
        report('waiting_pin');sys.exit(75)
    report('done')
    nr.atomic(out/'complete.json',read(progress))

if __name__=='__main__':main(*[Path(x).resolve() for x in sys.argv[1:4]],sys.argv[4])
