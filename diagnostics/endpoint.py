"""CRUX 30k endpoint on unconsumed blocks, same B/C memory within each paired contrast."""
import os,sys,json,copy,time
from pathlib import Path
from statistics import fmean
from unittest.mock import patch
from inspiration import Tape,block,digest,nc,load_pin,sha,from_dict

def score(run,control=None):
    t=Tape(shared=control)
    z=run(t)
    repeat=run(Tape(full=t.data))
    assert digest(z)==digest(repeat),'scoring drift'
    z.update(scoring_verified=True,fixed_tape=digest(t.data['control']))
    return z,t.data['control']

def compare(pair):
    x,y=pair
    assert x['block']==y['block'] and x['band']==y['band']
    assert x['control']==y['control'] and x['fixed_tape']==y['fixed_tape']
    assert x['scoring_verified'] and y['scoring_verified']
    return fmean(a['I']-b['I'] for a,b in zip(x['matrices'],y['matrices'],strict=True))

def main(f2,old,nd,out):
    import torch,native_run as nr
    assert __debug__ and os.environ['INA_NATIVE']=='1' and os.environ['VLLM_USE_V1']=='0'
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')
    assert out not in (f2,old,nd) and all((p/'DONE').is_file() for p in (f2,nd))
    def read(root,r,arm):
        state,p=load_pin(root/'pins'/f'r{r}')
        assert (p['bench'],p['mode'],p['arm'],p['round'],state['meta']['size'])==('crux','E3',arm,r,4)
        assert state['meta']['delayed']==(arm=='F2')
        return state,p
    def protocol(s):
        return {k:(dict(v,name='crux') if k=='config' else v) for k,v in s['meta'].items() if k not in ('arm','delayed')}
    init,_=read(f2,100,'F2')
    expected=protocol(init)
    cfg=from_dict(init['meta']['config'])
    del init
    cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg.policy.model=str((cache/'models'/'Qwen3-4B-Base').resolve())
    assert cfg.policy.prefix_caching is False
    e=nr.tasks.create('crux',str(cache/cfg.env.data_dir))
    comm=nr.Comm()
    group=nr.actors(cfg)
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    be=pol.backend
    be.omega_stream=False
    be.eos_ids=[151645,151643]
    cap=be.capacity
    assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
    router=nr.Router(group,pol,comm)
    hashes=[sha(Path(__file__)),sha(Path(__file__).with_name('inspiration.py'))]
    history={}
    version=0
    serial=0
    orig=nc.cycle
    def paired(*a):
        assert a[-1]=='H1'
        return orig(*a[:-1],'F2')
    def readjson(f):return json.loads(f.read_text())
    with patch.object(nc,'cycle',paired):
        for partner,root in [('F2',f2),('F2ND',old)]:
            base,p0=read(root,100,partner)
            assert protocol(base)==expected
            for i in (1,2):group[i].load_state(base['actors'][i]['adapter'],None)
            memory=base['memory']
            del base
            d=out/partner
            for arm,path in [('F2',f2),('F2ND',nd)]:
                state,p=read(path,500,arm)
                assert protocol(state)==expected
                group[0].load_state(state['actors'][0]['adapter'],None)
                del state
                version+=1
                router.publish(version)
                target=d/arm
                meta=dict(partner=partner,arm=arm,prefix=p0['sha256'],candidate=p['sha256'],scripts=hashes)
                if (target/'meta.json').exists():assert readjson(target/'meta.json')==meta
                else:nr.atomic(target/'meta.json',meta)
                for r in range(100017,100033):
                    dst=target/f'{r}.json'
                    ref=d/'controls'/f'{r}.json'
                    def run(tape):
                        z=block(pol,e,comm,router.select,memory,r,tape)
                        assert be.check_preemption()==0
                        return z
                    if dst.exists():
                        z=readjson(dst)
                    else:
                        saved=readjson(ref) if ref.exists() else None
                        if arm=='F2ND':assert saved
                        z,fixed=score(run,saved)
                        if saved is None:nr.atomic(ref,fixed)
                        if arm=='F2ND':compare([readjson(d/'F2'/dst.name),z])
                        nr.atomic(dst,z)
                    assert z['block']==r and z['scoring_verified'] and digest(readjson(ref))==z['fixed_tape']
                    serial+=1
                    prog=dict(done=serial,total=64,eval_pre=be.check_preemption(),time=int(time.time()))
                    f=out/'progress.json'
                    if not f.exists() or readjson(f)['done']<serial:nr.atomic(f,prog)
                    print('ENDPOINT',serial,partner,arm,r,flush=True)
            vals=[compare([readjson(d/a/f'{r}.json') for a in ('F2','F2ND')]) for r in range(100017,100033)]
            history[partner]=dict(paired=len(vals),delta=fmean(vals),wins=sum(v>0 for v in vals))
    assert serial==64 and be.check_preemption()==0
    pol.close()
    nr.atomic(out/'complete.json',history)
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
