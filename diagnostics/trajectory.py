"""Frozen B, C and memory. Use the original F3 (Knights) or F2 (CRUX) checkout."""
import os,sys,json,time,hashlib,signal
from pathlib import Path
from unittest.mock import patch
from collections import Counter
from statistics import fmean
from diagnostics.paired import load_pin,digest,nc,sha
from diagnostics.inspiration import block,matched
from rsi.core.config import from_dict

def summarize(blocks):
    out={}
    for control in (False,True):
        rows=[(z['band'],t) for z in blocks for g in z['sets'] if g['role']=='problem'
              for t in g['items'] if t['self_edit']==control]
        motifs=Counter()
        for band,t in rows:
            obj=t['obj']
            if isinstance(obj,dict) and 'ops' in obj:
                key=(band,tuple(str(x[0] if isinstance(x,list) else x).split('(')[0] for x in obj['ops']))
                if t['complete_mixed']:motifs[str(key)]+=1
        out['self' if control else 'inspired']=dict(n=len(rows),q=fmean(t['utility'] for b,t in rows),
            mixed=sum(t['complete_mixed'] for b,t in rows),hits=[sum(t['hits']==h for b,t in rows) for h in range(9)],
            structures=dict(motifs))
    out['delta']=out['inspired']['q']-out['self']['q']
    return out

def main(root,candidate,output):
    import native_run as nr
    import torch
    signal.signal(signal.SIGTERM,signal.SIG_DFL)
    assert __debug__ and os.environ['INA_NATIVE']=='1' and os.environ['VLLM_USE_V1']=='0'
    assert torch.cuda.device_count()==1 and os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')==str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    assert root==candidate and (root/'DONE').is_file()
    base,p0=load_pin(root/'pins/r100')
    name=p0['bench']
    size=base['meta']['size']
    assert (name,p0['arm'],size) in (('knights','F3',4),('crux','F2',8))
    assert p0['mode']=='E3' and p0['round']==100
    cfg=from_dict(base['meta']['config'])
    cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg.policy.model=str((cache/'models'/f'Qwen3-{size}B-Base').resolve())
    assert cfg.policy.prefix_caching is False
    data=str(cache/cfg.env.data_dir)
    e=nr.BaseKnights(data_dir=data) if name=='knights' else nr.tasks.create(name,data)
    comm=nr.Comm()
    group=nr.actors(cfg)
    for i,b in enumerate(group):
        b.load_state(base['actors'][i]['adapter'],None)
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    pol.backend.omega_stream=False
    pol.backend.eos_ids=[151645,151643]
    cap=pol.backend.capacity
    assert cap['max_num_seqs']==24 and cap['blocks']*.98>=cap['required']
    router=nr.Router(group,pol,comm)
    history={}
    controls={}
    original=nc.cycle
    def paired(*args):
        assert args[-1]=='H1'
        return original(*args[:-1],p0['arm'])
    output.mkdir(parents=True,exist_ok=True)
    n=20 if name=='knights' else 16
    script=digest([sha(Path(__file__)),sha(Path(__file__).with_name("inspiration.py"))])
    refs=output/"reference"
    refs.mkdir(exist_ok=True)
    with patch.object(nc,'cycle',paired):
        for stage in range(0,501,100):
            state,p=load_pin(root/'pins'/f'r{stage}')
            assert all(p[k]==p0[k] for k in ('arm','bench','mode','zero')) and p['round']==stage
            assert state['meta']==base['meta']
            group[0].load_state(state['actors'][0]['adapter'],None)
            del state
            router.publish(stage+1)
            folder=output/f'r{stage}'
            meta=dict(prefix=p0['sha256'],stage=stage,sha=p['sha256'],script=script,bench=name)
            if (folder/'meta.json').exists():assert json.loads((folder/'meta.json').read_text())==meta
            else:nr.atomic(folder/'meta.json',meta)
            batch=[]
            for i in range(n):
                r=100001+i
                dest=folder/f'{r}.json'
                def evaluate(tape):
                    z=block(pol,e,comm,router.select,base['memory'],r,tape)
                    assert pol.backend.check_preemption()==0
                    return z
                if dest.exists():z=json.loads(dest.read_text())
                else:
                    key=dict(script=script,partner=p0['sha256'],block=r)
                    z=matched(evaluate,refs/f'{r}.json',stage,key,nr.atomic)
                assert z['scoring_verified'] and z['fixed_tape']
                assert z['block']==r and z['control']==controls.setdefault(i,z['control']),'control drift'
                if not dest.exists():nr.atomic(dest,z)
                batch.append(z['stats'])
                nr.atomic(output/'progress.json',dict(done=(stage//100)*n+i+1,total=n*6,stage=stage,
                          eval_pre=0,time=int(time.time())))
                print('DIAG',stage,i+1,n,flush=True)
            history[str(stage)]=summarize(batch)
            nr.atomic(folder/'summary.json',history[str(stage)])
    pol.close()
    nr.atomic(output/'complete.json',history)
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
