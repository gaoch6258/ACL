"""O7: only shard whole solver requests. Reference results alone drive the acceptance round."""
import os,sys,time,json,random,copy,subprocess,socket,itertools,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
from multiprocessing.connection import Connection

def compact(outs):
    return [[(list(c.token_ids),c.finish_reason) for c in o.outputs] for o in outs]

def shard(prompts,params):
    assert len(prompts)==len(params) and len(params) in (12,48)
    assert all(p.n==8 and p.max_tokens==2048 and p.seed is not None for p in params)
    return [[i for i in range(len(params)) if i%4//2==half] for half in (0,1)]

def assemble(left,right,a,b):
    assert len(left)==len(right)==len(a)==len(b)
    rows=[None]*(len(a)+len(b))
    for i,row in zip(left+right,a+b,strict=True):
        assert rows[i] is None and len(row)==8
        rows[i]=NS(outputs=[NS(token_ids=ids,finish_reason=end) for ids,end in row])
    return rows

def identity():
    import torch
    assert __debug__ and os.environ['VLLM_USE_V1']=='0' and os.environ['INA_NATIVE']=='1'
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')

def serve(fd):
    from rsi.policy.backend import VLLMBackend,bounded_rollout
    import ctypes,signal
    assert ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)==0
    link=Connection(fd)
    identity()
    args,kw=link.recv()
    be=VLLMBackend(*args,**kw)
    link.send(be.capacity)
    while True:
        msg=link.recv()
        if msg is None:break
        prompts,params,lora=msg
        assert len(params) in (6,24)
        out,peak,refills=bounded_rollout(be.llm.llm_engine,prompts,params,lora,be.llm.request_counter,be.check_preemption)
        link.send((compact(out),peak,refills,be.check_preemption()))

def main():
    import torch,numpy as np
    import native_run as nr
    import rsi.policy.backend as be
    import fcntl
    assert sys.argv[1:3]==['formal','0'] and os.environ['INA_ARM']=='O7' and os.environ['INA_BENCH']=='omega6'
    out=Path(sys.argv[3])
    last=(out/'ckpt/LATEST').read_text().strip()
    r=int(last.split('-')[-1].split('.')[0])+1
    assert r>1 and (out/'ckpt'/last).is_file()
    identity()
    device=os.environ['PAIR_GPU']
    lock=open('/tmp/field-q3-%s-%s.lock'%(os.getuid(),device),'a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def query(q):return subprocess.check_output(['nvidia-smi','-i',device,'--query-'+q,'--format=csv,noheader'],text=True).strip()
    uuid=query('gpu=uuid')
    assert uuid.startswith('GPU-') and uuid!=os.environ['INA_EXPECTED_UUID'] and not query('compute-apps=pid')
    a,b=socket.socketpair()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.getenv('PAIR_DEVICE',device),INA_EXPECTED_UUID=uuid)
    child=subprocess.Popen([sys.executable,'-u',__file__,'serve',str(b.fileno())],env=env,pass_fds=(b.fileno(),))
    b.close()
    link=Connection(a.detach())
    def receive():
        if not link.poll(900):raise TimeoutError('secondary')
        return link.recv()
    original,init,atomic=be.bounded_rollout,be.VLLMBackend.__init__,nr.atomic
    shadow=itertools.count(1000000000)
    stats=dict(mode='probe',round=r,checkpoint=last,tests=[],script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dest=out.parent/'pair_gate.json'
    def report(mode):
        stats.update(mode=mode,time=int(time.time()))
        atomic(dest,stats)
        print('PAIR_GATE',json.dumps(stats),flush=True)
    def close():
        if not lock.closed:
            try:
                if child.poll() is None:
                    link.send(None)
                    child.wait(timeout=15)
            except Exception:pass
            if child.poll() is None:child.kill()
            child.wait()
            lock.close()
    def start(self,*args,**kw):
        link.send((args,kw))
        init(self,*args,**kw)
        stats['peer']=receive()
        stats['main']=self.capacity
        report('probe')
    def split(engine,prompts,params,lora,counter,check):
        left,right=shard(prompts,params)
        def part(ids):return ([prompts[i] for i in ids],[params[i] for i in ids],lora)
        link.send(part(right))
        x,p,f=original(engine,*part(left),counter,check)
        y,q,g,pre=receive()
        assert pre==0 and check()==0 and max(p,q)<=24
        return assemble(left,right,compact(x),y),max(p,q),f+g
    def rollout(engine,prompts,params,lora,counter,check):
        args=(engine,prompts,params,lora,counter,check)
        if stats['mode']=='single':return original(*args)
        if stats['mode']=='dual':return split(*args)
        frozen=copy.deepcopy((prompts,params))
        t=time.monotonic()
        ref=original(*args)
        s=time.monotonic()
        py,nu,cpu,gpu=random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state()
        test=split(engine,*frozen,lora,shadow,check)
        random.setstate(py)
        np.random.set_state(nu)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        x,y=compact(ref[0]),compact(test[0])
        diff=sum(i!=j for u,v in zip(x,y,strict=True) for i,j in zip(u,v,strict=True))
        stats['tests'].append(dict(groups=len(x),different=diff,samples=8*len(x),single_s=s-t,parallel_s=time.monotonic()-s,pre=check()))
        report('probe')
        return ref
    def record(p,obj,*args,**kw):
        result=atomic(p,obj,*args,**kw)
        if p.name==f'round-{r:06d}.json' and p.parent.name=='rounds' and stats['mode']=='probe':
            tests=stats['tests']
            assert [z['groups'] for z in tests]==[12,48] and obj['train_preemptions']==0
            evals=[json.loads(x) for x in (out/'evals.jsonl').read_text().splitlines() if x.strip()]
            assert evals and evals[-1]['eval_preemptions']==0
            a=sum(z['single_s'] for z in tests)
            b=sum(z['parallel_s'] for z in tests)
            fixed=max(0,obj['ranks'][0]['sec']-a-b)+evals[-1]['sec']*60/1024
            gain=(fixed+a)/(fixed+b)
            stats.update(projected=gain,eval_q=evals[-1]['questions'],eval_pre=0,norms=[v['norm'] for v in obj['ranks'][0]['updates']])
            ok=not any(z['different'] for z in tests) and gain>=1.4 and any(stats['norms'])
            if not ok:close()
            report('dual' if ok else 'single')
        return result
    try:
        report('probe')
        be.VLLMBackend.__init__=start
        be.bounded_rollout=rollout
        nr.atomic=record
        nr.main()
    except BaseException:
        report('failed')
        raise
    finally:close()
if __name__=='__main__':
    if sys.argv[1]=='serve':serve(int(sys.argv[2]))
    else:main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
