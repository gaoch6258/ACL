"""GRPO on the original shuffled train splits with the F4 native scoring stack."""
import os, sys, math, time, json, random, hashlib
from importlib.metadata import version
from pathlib import Path
import majority
import native_run as common
from native_run import atomic, torch, np, BasePolicy, Learner, Comm, load, LocalMirror, evaluate
from rsi.train.local_ckpt import sha,latest
from rsi.policy.learner import TrainSample
from rsi.policy.policy import Gen
from grpo_bank import build, schedule, BUDGET
from set_env import SIZES

def setup(b, size, model):
    large=size==8
    return load(f'configs/mt_o1_{b}.yaml',[
        f'name=grpo30-{size}b-{b}',f'policy.model={model}', 'solve.probes=[]',
        'policy.proposer_weight=0.0','policy.solver_weight=1.0',
        'policy.updates_per_round=4','policy.dtype=bf16','policy.lr=0.00001',
        'policy.sleep_between_phases=false','policy.prefix_caching=false',
        'policy.train_token_budget='+('3072' if large else '4096'),
        'policy.gradient_checkpointing='+('true' if large or b=='erdos' else 'false'),
        'policy.max_model_len='+('5120' if b=='erdos' else '4096'),
        'policy.gpu_memory_utilization='+('0.56' if large else '0.48'),
        'run.seed=17',f'run.question_budget={BUDGET}','run.eval_every_questions=1024',
        'run.save_every=4','run.eval_limit=0'])

MODE29 = "crux-unique-repeated-v1"

def migration_meta(meta):
    """Derive the exact original config, without weakening other source checks."""
    if (meta["arm"],meta["bench"],meta["size"]) != ("TTRL","crux",4):
        raise ValueError("wrong run for mode29 migration")
    old=dict(meta)
    del old["continuation"]
    old["sources"]=dict(meta["sources"], **{
        "train_fixed.py":"b8534e0fa09c68eb86a230a7cd2f6165f7b179c406106045391602f2a41c568c",
        "majority.py":"c7542dfb99c1b3da39b5ebf01a7d95e9d5534796f09bc29447418a380a6395cd"})
    return old

def migration_state(z,meta):
    if z["meta"]==meta:
        if z["round"]<=39 or z["questions"]<=1248:
            raise ValueError("invalid continuation boundary")
        return False
    if (z["meta"]!=migration_meta(meta) or
        tuple(z[k] for k in ("round","questions","steps","miss","pending","calls"))!=(39,1248,8,8,False,39)
        or [e["questions"] for e in z["evals"]]!=[0,1024]):
        raise ValueError("not the reviewed R39 stop")
    return True

def update(env,policy,learner,comm,batch,mode29=False):
    requests=[Gen(policy.render(env.solver_prompt(t)),8,env.solver_max_tokens) for t in batch]
    outs=policy.generate(requests)
    stats=[]
    labeler={"TTRL":majority.vote,"EMPO":majority.empo}[os.environ["INA_ARM"]]
    if mode29:
        assert os.environ["INA_ARM"]=="TTRL" and env.name=="crux"
        labeler=majority.unique_mode
    rows=[]; hits=[]; truncated=0; informative=0
    for t,req,answers in zip(batch,requests,outs,strict=True):
        assert len(answers)==8 and all(ids for ids,_,_ in answers)
        assert t.gold is None
        rewards,info=labeler(env.name,answers)
        stats.append(info)
        grades=[(v,v>0) for v in rewards]
        truncated+=info["truncated"]
        hits.append(info["top"])
        mu=sum(v for v,_ in grades)/8
        sd=math.sqrt(sum((v-mu)**2 for v,_ in grades)/7)
        informative+=int(sd>0)
        prompt=policy.encode(req.prompt)
        n=min(8,len(batch)-(len(rows)//64)*8)
        for (ids,_,_),(reward,_) in zip(answers,grades):
            rows.append(TrainSample(prompt,ids,(reward-mu)/(sd+1e-4),1/(8*n),None,'answer'))
    assert len(rows)==8*len(batch)
    pre=policy.backend.check_preemption()
    stream,=policy.backend.stream_stats
    policy.backend.stream_stats=[]
    assert stream['groups']==len(batch) and 0<stream['peak']<=24
    norms=[]
    for i in range(0,len(rows),64):
        learner.accumulate(rows[i:i+64])
        norm=learner.step(comm)
        assert math.isfinite(norm) and all(math.isfinite(z) for z in learner.last_role_norms.values())
        norms.append(norm)
    assert (max(norms)>0)==(informative>0)
    return dict(train_preemptions=pre,stream=stream,norms=norms,hits=hits,pseudo=stats,
                informative=informative,truncated=truncated,solver_samples=len(rows))

def main(out):
    b=os.environ['INA_BENCH']; size=int(os.environ['INA_F_SIZE'])
    cache=Path(os.environ['RSI_NODE_CACHE'])
    assert __debug__ and os.getenv('INA_NATIVE')=='1' and os.getenv('VLLM_USE_V1')=='0'
    assert os.environ['INA_ARM'] in ('TTRL','EMPO') and size==4 and b in ('crux','erdos')
    vs={k:version(k).split('+')[0] for k in ('torch','vllm','peft','transformers')}
    assert vs==dict(torch='2.6.0',vllm='0.8.5.post1',peft='0.14.0',transformers='4.51.1'),vs
    import vllm
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    assert Qwen3ForCausalLM.__module__=='vllm.model_executor.models.qwen3'
    assert Path(vllm.__file__).resolve().is_relative_to(cache.resolve())
    assert 'rsi.policy.vllm_qwen3' not in sys.modules
    comm=Comm()
    assert comm.world==1 and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').lower()==os.environ['INA_EXPECTED_UUID'][4:].lower()
    model=cache/'models'/f'Qwen3-{size}B-Base'
    cfg=setup(b,size,str(model.resolve()))
    pc=cfg.policy
    assert pc.role_balance and (pc.lora_rank,pc.lora_alpha)==(16,32)
    env,bank,hashes=build(b,Path(os.getenv('GRPO_DATA',cache)))
    sources={str(p):sha(p) for p in [*Path('rsi').rglob('*.py'),*Path('.').glob('*.py')]}
    meta=dict(arm=os.environ['INA_ARM'],label_source='unlabeled-train-bank',size=size,bench=b,versions=vs,sources=sources,hashes=hashes,
              config=cfg.to_dict(),train_max_seqs=24,eval_max_seqs=24)
    config=out/'config.json'
    mode29=os.getenv("INA_TTRL_CONTINUATION","")
    if mode29:
        if mode29!=MODE29:raise ValueError("unknown continuation")
        meta["continuation"]=dict(reward=MODE29,after_groups=1248,previous="strict-5-of-8")
        if json.loads(config.read_text())!=migration_meta(meta):
            raise ValueError("unexpected base configuration or source hashes")
        config=out/"config.mode29.json"
    if config.exists():assert json.loads(config.read_text())==meta
    else:atomic(config,meta)
    torch.manual_seed(17)
    learner=Learner(pc,0.8)
    learner.role_shares={'answer':1.}
    policy=BasePolicy(pc,seed=17,learner=learner)
    be=policy.backend
    be.omega_stream=True
    be.stream_tokens=env.solver_max_tokens
    be.eos_ids=[151645,151643]
    atomic(out/'capacity.json',be.capacity)
    mirror=LocalMirror(out,cache/'ckpt',3)
    r=q=miss=steps=0
    elapsed=0.
    history=[]
    pending=True
    def digest():
        return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in learner.params.values())).hexdigest()
    resume=mirror.resume_path()
    if resume:
        z=torch.load(resume,map_location='cpu',weights_only=False)
        migrate=migration_state(z,meta) if mode29 else False
        if not migrate:assert z['meta']==meta
        if migrate:
            saved=mirror.remote/resume.name
            checksum=sha(saved)
            if checksum!=sha(resume) or checksum!=(saved.parent/(saved.name+'.sha256')).read_text().strip():
                raise IOError("R39 durable/local discrepancy")
            print("MODE29_RESUME",z['round'],z['questions'],z['steps'],checksum,flush=True)
        learner.load_state(z['adapter'],z['optimizer'])
        assert digest()==z['digest']
        r,q,miss,steps,elapsed,history,pending=[z[k] for k in ('round','questions','miss','steps','elapsed','evals','pending')]
        be.calls=z['calls']
        random.setstate(z['py']);np.random.set_state(z['np'])
        torch.set_rng_state(z['cpu']);torch.cuda.set_rng_state(z['gpu'])
        del z
        if migrate:
            # The old streak remains in R39. The new rule has its own 8-round fuse.
            atomic(out/'mode29-origin.json',dict(round=r,q=q,steps=steps,miss=miss,sha256=checksum,
                calls=be.calls,evaluations=len(history),adapter_sha256=digest(),policy=MODE29))
            miss=0
        if miss>=8:raise RuntimeError('no signal, needs review')
    else:
        if mode29:raise ValueError("continuation requires checkpoint")
        assert not (out/'rounds').exists()
        random.seed(17);np.random.seed(17);torch.manual_seed(17)
    policy.version=r-1
    policy.sync()
    def save():
        name=f'round-{r:06d}.pt'
        mirror.save(name,dict(meta=meta,adapter=learner.adapter_state(),optimizer=learner.opt.state_dict(),
            digest=digest(),round=r,questions=q,miss=miss,steps=steps,elapsed=elapsed,evals=history,pending=pending,
            calls=be.calls,py=random.getstate(),np=np.random.get_state(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
    def verify():
        mirror.flush()
        name=latest(mirror.remote)
        assert name==latest(mirror.local)==f'round-{r:06d}.pt'
        return (mirror.remote/(name+'.sha256')).read_text().strip()
    def assess():
        nonlocal pending
        verify()
        begin=time.monotonic()
        calls=be.calls
        be.seed=19
        be.calls=0
        dest=out/'assess'/f'q{q:06d}'/'C'
        dest.mkdir(parents=True,exist_ok=True)
        (dest/'evals.jsonl').unlink(missing_ok=True)
        scores=evaluate(env,policy,comm,list(SIZES[b]),env.solver_max_tokens,dest,r,q)
        be.seed=17
        be.calls=calls
        assert all(scores[k]['total']==n for k,n in SIZES[b].items())
        row=dict(round=r,questions=q,agents={'C':scores.get('test',scores)},eval_max_seqs=24,
                 eval_preemptions=be.check_preemption(),sec=time.monotonic()-begin)
        if not r:atomic(out/'zero.json',common.zero_signature(out))
        history.append(row)
        atomic(out/'evals.jsonl',''.join(json.dumps(h)+'\n' for h in history))
        pending=False
        save();verify()
        print('GRPO_EVAL',row,flush=True)
    if not resume:save()
    if pending:assess()
    for idx,(epoch,offset,batch) in enumerate(schedule(bank,b=='omega6'),1):
        if idx<=r:continue
        if common.stopping or (out.parent/'HOLD').exists():break
        assert offset==q and idx==r+1
        begin=time.monotonic()
        gate=idx in (1,3,10) or (mode29 and (idx in (40,42,49) or steps==8))
        before=digest() if gate else None
        stats=update(env,policy,learner,comm,batch,bool(mode29))
        if mode29:
            ps=stats["pseudo"]
            stats.update(reward_rule=MODE29, strict_informative=sum(5<=p["top"]<8 for p in ps),
                tied=sum(p["tied"] for p in ps),valid=sum(p["valid"] for p in ps),
                top_hist=[sum(p["top"]==n for p in ps) for n in range(9)])
            assert stats["informative"]==sum(p["informative"] for p in ps)
            assert stats["train_preemptions"]==0
        nz=sum(v>0 for v in stats['norms'])
        steps+=nz
        miss=0 if nz else miss+1
        r=idx;q+=len(batch)
        policy.sync()
        assert policy.version==r
        dt=time.monotonic()-begin;elapsed+=dt
        stats.update(round=r,questions=q,epoch=epoch+1,sec=dt,qph=q*3600/elapsed,steps=steps,
                     task_ids=[t.key for t in batch])
        if gate and mode29:
            stats['adapter_changed']=before!=digest()
            assert stats['adapter_changed']==bool(nz)
            print("MODE29_SIGNAL",r,q,stats['informative'],stats['strict_informative'],nz,stats['adapter_changed'],flush=True)
        atomic(out/'rounds'/f'round-{r:06d}.json',stats)
        pending=q//1024>offset//1024 or q==BUDGET
        print('VOTE_TRAIN',r,q,steps,stats['qph'],flush=True)
        if gate or pending or r%4==0 or common.stopping or miss>=8:save()
        if gate:
            ck=verify()
            assert (before!=digest())==bool(nz)
            if r>=3:
                assert steps>0
                assert stats['qph']>=100 or stats['stream']['tokens']/stats['stream']['sec']>=300
            gate_folder='mode29-checks' if mode29 else 'acceptance'
            atomic(out/gate_folder/f'r{r}.json',dict(groups=q,optimizer_steps=steps,qph=stats['qph'],
                sha256=ck,train_pre=be.check_preemption(),eval_pre=history[-1]['eval_preemptions']))
        if miss>=8:raise RuntimeError('8 consecutive rounds without an update')
        if common.stopping or (out.parent/'HOLD').exists():break
        if pending:assess()
    save();marker=verify()
    if q==BUDGET and not pending:
        assert len(history)==31 and history[-1]['questions']==BUDGET and steps>0
        atomic(out/'DONE',dict(questions=q,steps=steps,sha256=marker))
    mirror.close();policy.close()

if __name__=='__main__':main(Path(sys.argv[1]))
