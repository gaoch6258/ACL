"""Frozen B, C and memory. Use the original F2 (CRUX) checkout."""
import os,sys,json,time,hashlib,signal
from pathlib import Path
from unittest.mock import patch
from collections import Counter
from statistics import fmean
from diagnostics.paired import load_pin,block,digest,nc,sha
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
            structures=dict(motifs),distinct=len({str(t['key']) for b,t in rows}),copies=sum(t['copy'] for b,t in rows),changed=sum(t['key']!=t['draft_key'] for b,t in rows))
    out['delta']=out['inspired']['q']-out['self']['q']
    return out

def main(root,candidate,output):
    import native_run as nr
    import torch
    signal.signal(signal.SIGTERM,signal.SIG_DFL)
    assert __debug__ and os.environ['INA_NATIVE']=='1' and os.environ['VLLM_USE_V1']=='0'
    assert torch.cuda.device_count()==1 and os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')==str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    assert output not in (root,candidate)
    base,p0=load_pin(root/'pins/r100')
    name=p0['bench']
    size=base['meta']['size']
    assert name=='crux' and p0['arm'] in ('F2','F2ND') and size==4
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
        return original(*args[:-1],'F2')
    output.mkdir(parents=True,exist_ok=True)
    n=20 if name=='knights' else 16
    script=sha(Path(__file__))
    with patch.object(nc,'cycle',paired):
        for stage in range(0,401,100):
            state,p=load_pin(candidate/'pins'/f'r{stage}')
            assert all(p[k]==p0[k] for k in ('bench','mode')) and p['round']==stage
            assert p['arm'] in ('F2','F2ND')
            if stage==0:arm=p['arm']
            assert arm==p['arm']
            def protocol(m):
                assert m['delayed']==(m['arm']=='F2')
                return {k:(dict(v,name='crux') if k=='config' else v)
                        for k,v in m.items() if k not in ('arm','delayed')}
            assert protocol(state['meta'])==protocol(base['meta']), 'training protocol mismatch'
            group[0].load_state(state['actors'][0]['adapter'],None)
            del state
            router.publish(stage+1)
            folder=output/f'r{stage}'
            meta=dict(candidate=arm,partner=p0['arm'],prefix=p0['sha256'],stage=stage,sha=p['sha256'],script=script,bench=name)
            if (folder/'meta.json').exists():assert json.loads((folder/'meta.json').read_text())==meta
            else:nr.atomic(folder/'meta.json',meta)
            batch=[]
            for i in range(n):
                r=100001+i
                dest=folder/f'{r}.json'
                def evaluate():
                    z=block(pol,e,comm,router.select,base['memory'],r)
                    assert pol.backend.check_preemption()==0
                    return z
                if dest.exists():z=json.loads(dest.read_text())
                else:
                    z=evaluate()
                    if i==0:assert digest(evaluate())==digest(z),'replay mismatch'
                assert z['block']==r and z['control']==controls.setdefault(i,z['control']),'control drift'
                if not dest.exists():nr.atomic(dest,z)
                batch.append(z['stats'])
                nr.atomic(output/'progress.json',dict(done=(stage//100)*n+i+1,total=n*5,stage=stage,
                          eval_pre=0,time=int(time.time())))
                print('DIAG',stage,i+1,n,flush=True)
            history[str(stage)]=summarize(batch)
            nr.atomic(folder/'summary.json',history[str(stage)])
    pol.close()
    nr.atomic(output/'complete.json',history)
if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
