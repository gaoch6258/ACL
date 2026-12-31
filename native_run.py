import os, sys
import seed_plan as sp

if (
    len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 1
    or int(os.getenv("WORLD_SIZE", 1)) != 1
):
    raise RuntimeError("Select exactly one GPU with launch_native.sh")
import json, signal, random, time, copy, hashlib, shutil, math
from pathlib import Path

stopping = False


def stop(*_):
    global stopping
    stopping = True


signal.signal(signal.SIGTERM, stop)
import torch, numpy as np
from rsi.core.comm import Comm
from rsi.core.config import load
from rsi.policy.learner import Learner
import set_env as tasks
from native_cycle import cycle, ARMS, ROLES
from field_base import BasePolicy, BaseKnights
from rsi.train.local_ckpt import LocalMirror
from set_memory import Memory
from rsi.eval.holdout import evaluate

names = ["default", "agentB", "agentC"]


def atomic(p, obj, binary=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("wb") as f:
        if binary:
            torch.save(obj, f)
        else:
            f.write(
                (
                    obj if isinstance(obj, str) else json.dumps(obj, allow_nan=False)
                ).encode()
            )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def actors(cfg):
    torch.manual_seed(sp.TRAIN)
    a = Learner(cfg.policy, cfg.propose.temperature)
    group = [a]
    for i in [1, 2]:
        torch.manual_seed(sp.role(i))
        a.model.add_adapter(names[i], copy.deepcopy(a.model.peft_config["default"]))
        a.model.set_adapter(names[i])
        b = copy.copy(a)
        b.params = {k: v for k, v in a.model.named_parameters() if v.requires_grad}
        assert len(b.params) == len(a.params) and all(
            "." + names[i] + "." in k for k in b.params
        )
        for v in b.params.values():
            v.data = v.data.float()
        b.opt = torch.optim.AdamW(
            b.params.values(), lr=cfg.policy.lr, weight_decay=0.0, fused=True
        )
        b._role_grads, b._role_weight, b.last_role_norms = {}, {}, {}
        group.append(b)
    assert len({id(v) for b in group for v in b.params.values()}) == 3 * len(a.params)
    a.model.set_adapter("default")
    return group


class Router:
    def __init__(self, group, policy, comm):
        self.group, self.policy, self.comm = group, policy, comm
        self.be = policy.backend
        self.calls = [0] * 3
        self.active = None

    def counts(self):
        if self.active is not None:
            self.calls[self.active] = self.be.calls
        return self.calls.copy()

    def select(self, i):
        assert i in (0, 1, 2)
        self.counts()
        self.active = i
        self.be.seed = sp.role(i,self.comm.rank)
        self.be.calls = self.calls[i]
        self.be.lora = self.requests[i]
        self.policy.learner = self.group[i]

    def publish(self, version):
        path = self.policy._dir / f"v{version}"
        self.group[0].model.save_pretrained(
            str(path), safe_serialization=True, selected_adapters=names
        )
        requests = []
        for i, name in enumerate(names):
            dest = path / name if i else path
            assert (dest / "adapter_model.safetensors").is_file()
            self.be.load_adapter(str(dest), 3 * version + i)
            requests.append(self.be.lora)
        self.comm.barrier()
        self.policy.version = version
        self.requests = requests
        self.select(0)
        if version >= 2:
            shutil.rmtree(self.policy._dir / f"v{version - 2}", ignore_errors=True)


def zero_signature(out):
    paths=sorted((out/"assess"/"q000000").glob("*/eval/*.json"))
    assert paths
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    from importlib.metadata import version
    assert __debug__ and os.environ["INA_NATIVE"]=="1" and os.environ["VLLM_USE_V1"]=="0"
    from rsi.policy.backend import U
    cache=Path(os.environ["RSI_NODE_CACHE"])
    versions={k:version(k) for k in ("vllm","torch","transformers","peft")}
    assert {k:v.split("+")[0] for k,v in versions.items()}==dict(
        vllm="0.8.5.post1",torch="2.6.0",transformers="4.51.1",peft="0.14.0"),versions
    import vllm
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    assert Qwen3ForCausalLM.__module__=="vllm.model_executor.models.qwen3"
    assert Path(vllm.__file__).resolve().is_relative_to(Path("/usr/local/lib/python3.10/dist-packages/vllm") if U==8 else cache.resolve())
    assert not any("overlay" in p for p in sys.path) and "rsi.policy.vllm_qwen3" not in sys.modules
    print("INA_NATIVE",versions,vllm.__file__,flush=True)
    stage, limit, path = sys.argv[1:]
    limit = int(limit)
    out = Path(path)
    assert stage in ("formal", "trial")
    bench = os.getenv("INA_BENCH", "crux")
    assert bench in tasks.SIZES
    arm=os.environ["INA_ARM"]
    import omega_edits as oe
    if U==8:assert arm in ("F4SELF","F4ABS","F4ND") and bench in ("erdos","crux") and stage=="formal"
    graph_h=bench=="erdos" and arm.startswith("H")
    compact=graph_h or arm.startswith("F4")
    assert compact==(os.getenv("INA_ERDOS_40G")=="1")
    import final_three as f3, final_four as f4
    slow=arm in f4.ARMS
    from final_two import ARMS as finals
    final=arm in finals
    if final:
        assert stage=='formal' and os.environ['INA_F_SIZE'] in ('4','8')
    large=arm in oe.LARGE or (final and os.environ['INA_F_SIZE']=='8')
    if arm in oe.ARMS:
        assert bench=="omega6"
    special=ARMS[arm][2]
    assert arm!="V7" or bench in ("crux","omega6")
    budget=30000
    memory = Memory()
    stale = 0
    comm = Comm()
    assert comm.world == 1 and torch.cuda.device_count() == 1
    expected = os.environ["INA_EXPECTED_UUID"].removeprefix("GPU-").lower()
    assert (
        str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower() == expected
    )
    formal = stage == "formal"
    assert (formal and not limit) or (not formal and limit > 0)
    cfg = load(
        f"configs/mt_o1_{bench}.yaml",
        [
            "name=native-"+arm+"-"+bench+"-"+stage,
            "policy.model=" + str(Path(os.environ["INA_MODEL"]).resolve()),
            "solve.probes=[]",
            "policy.updates_per_round=1",
            "policy.train_token_budget=3072" if large or graph_h else "policy.train_token_budget=4096",
            "policy.dtype=bf16",
            "policy.sleep_between_phases=false",
            "policy.gpu_memory_utilization=0.54" if U==8 else
            "policy.gpu_memory_utilization=0.68" if compact else
            "policy.gpu_memory_utilization=0.50" if large else "policy.gpu_memory_utilization=0.44",
            "policy.prefix_caching=false",
            "policy.gradient_checkpointing=true" if large or compact else "policy.gradient_checkpointing=false",
            "policy.lr=0.00001",
            f"run.question_budget={budget}",
            f"run.seed={sp.TRAIN}",
            "run.eval_every_questions=1024",
            "run.save_every=4",
            "run.eval_limit=" + ("0" if formal else "32"),
        ],
    )
    pc = cfg.policy
    assert pc.role_balance and (pc.lora_rank,pc.lora_alpha)==(16,32)
    data=str(cache/cfg.env.data_dir)
    env=BaseKnights(data_dir=data) if bench=="knights" else tasks.create(bench,data)
    assert pc.model==str((cache/"models"/("Qwen3-8B-Base" if large else "Qwen3-4B-Base")).resolve())
    sizes = tasks.SIZES[bench]
    assert all(len(env.holdout(k)) == n for k, n in sizes.items())
    sources = list(Path("rsi").rglob("*.py")) + list(Path(".").glob("*.py"))
    meta=dict(arm=arm,special=special,versions=versions,config=cfg.to_dict(),seeds=[sp.role(i) for i in range(3)],train_seed=sp.TRAIN,eval_seed=sp.EVAL,seed_protocol="f4-v1",
              world=1,eval_max_seqs=U,train_max_seqs=U,
              sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    from fork_v6 import fork_digest, fork_state
    import explore, higher
    is_h=arm in higher.ARMS or final
    omega_h=is_h and bench=="omega6"
    if graph_h:
        test_sha=hashlib.sha256((Path(data)/"test.jsonl").read_bytes()).hexdigest()
        assert test_sha=="4e4cba90d7d5fbb35bb6f3916a43a31363b134b04043fb09a274043fe0feb4e8"
        assert env.solver_max_tokens==1024 and len(env.holdout("test"))==296
        meta.update(erdos_sha256=test_sha,kv_blocks=6400,head_chunk=512)
    if final:
        meta.update(h_start=0,delayed=arm!='F2ND',student_feedback=True,
                    trial_required=False,acceptance_rounds=[3,10],rollout=f'bounded-u{U}',
                    sampling='standard' if bench=='omega6' else 'E3',
                    structural=bench=='omega6',size=8 if large else 4,local_columns=2)
        if slow:
            meta.update(head_chunk=256 if U==8 else 512,kv_blocks=2112 if U==8 else 6400,f4=f4.config(arm,bench,meta['size']),delayed=arm in ('F4','F4SHUF','F4ABS'),
                        student_feedback=False,local_columns=2 if bench=='knights' else 0,
                        sampling='E3' if bench in ('knights','crux') else 'standard')
        if arm in f3.ARMS:meta["f3"]=f3.config(arm,bench,meta["size"])
        if bench=='erdos':
            meta['erdos_sha256']=hashlib.sha256((Path(data)/'test.jsonl').read_bytes()).hexdigest()
            assert meta['erdos_sha256']=='4e4cba90d7d5fbb35bb6f3916a43a31363b134b04043fb09a274043fe0feb4e8'
    elif is_h:
        higher.meta_update(meta,formal,out)
        if formal and not (omega_h or graph_h): fork_state=higher.fork
    if arm in oe.ARMS:
        meta.update(structural=arm in oe.EDIT,feedback=arm in oe.FEEDBACK,
                    valid_only=arm=="O6",concise=arm=="O7",trial_required=True,
                    rollout="bounded-u24",edit_loss="choice")
        if formal:
            from omega_release import validate_pass
            validate_pass(Path(os.getenv("INA_O_TRIAL_DIR",out.parent/"trial")),meta)
    if arm.startswith("E"):
        assert bench==("knights" if arm=="E6" else "crux")
        meta.update(sampling=explore.sampling(arm),fork=fork_digest(arm) if formal else None)
    previous = None
    if comm.is_main:
        if (out / "config.json").exists():
            old = json.loads((out / "config.json").read_text())
            if old != meta and sp.TRAIN!=17:raise ValueError("replica mismatch")
            if old != meta:
                from omega_release import validate_previous
                if U==8 and arm=="F4ND" and bench=="erdos":
                    expected=dict(meta["sources"])
                    # Only a measured, throughput-only U8 hold at R3 can transition.
                    expected.update({"native_run.py":"dd2a7fee0f8196bde2d1864e0b8800decff1929a201515784f0d0795e94f3f75","native_check.py":"686f09de573db1a69670dd1450b640c75fc732c114e3e7c62c08a55d8f79266c"})
                    assert old==dict(meta,sources=expected)
                    assert (out/"ckpt/LATEST").read_text().strip()=="round-000003.pt"
                    assert not (out/"acceptance/r3.json").exists()
                else:
                    assert formal and arm in oe.ARMS
                    validate_previous(old,meta)
                previous = old
        else:
            atomic(out / "config.json", meta)
    group = actors(cfg)
    for i,b in enumerate(group):
        b.role_shares={ROLES[i]:1.} if special else dict(inspire=.25,problem=.25,answer=.50)
    if is_h:
        group[0].keep_zero_kl=True
    if compact:
        for actor in group:actor.HEAD_CHUNK=meta["head_chunk"]
        torch.cuda.empty_cache()
    policy=BasePolicy(pc,seed=sp.TRAIN,learner=group[0])
    policy.backend.omega_stream = arm in oe.ARMS or omega_h or graph_h or final
    if final:policy.backend.stream_tokens=env.solver_max_tokens
    if graph_h:
        policy.backend.stream_tokens=1024
        assert policy.backend.capacity["blocks"]==meta["kv_blocks"]
    policy.backend.eos_ids=[151645,151643]
    atomic(out/"capacity.json",policy.backend.capacity)
    mirror=LocalMirror(out,cache/"ckpt",3)
    router = Router(group, policy, comm)
    r = q = 0
    history = []
    pending = True
    resume=mirror.resume_path()
    if previous and not resume:
        raise RuntimeError("missing pre-upgrade checkpoint")
    importing=bool(not resume and meta.get('fork'))
    stage_ref=None
    if importing or resume:
        state=fork_state(meta) if importing else torch.load(resume,map_location="cpu",weights_only=False)
        state_meta_old = state["meta"] != meta
        if not importing:
            assert state["meta"]==meta or (previous and state["meta"]==previous)
        assert len(state["actors"]) == 3
        r, q, history, pending = map(
            state.get, ["round", "questions", "evals", "pending"]
        )
        assert r == state["version"]
        memory = state["memory"]
        stale = state["stale"]
        assert q==60*r
        if stale >= 8:
            raise RuntimeError(
                "checkpoint flagged for review after eight no-signal rounds"
            )
        for b, z in zip(group, state["actors"], strict=True):
            assert z["adapter"].keys() == b.params.keys()
            b.load_state(z["adapter"], z["optimizer"])
        rng = state["rng"][comm.rank]
        router.calls = rng["calls"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["gpu"])
        saved_digests = state["digests"]
        if arm=="H4" and resume:
            stage_ref=state.get("stage_ref")
            assert higher.boundary(r,formal) or stage_ref is not None
        if arm=='F3' and resume:
            stage_ref=state['stage_ref']
            assert r%f3.CYCLE<=f3.OPEN or stage_ref is not None
        del state
    else:
        random.seed(sp.TRAIN + comm.rank)
        np.random.seed(sp.TRAIN + comm.rank)
        torch.manual_seed(sp.TRAIN + comm.rank)

    def fingerprint():
        return [
            hashlib.sha256(
                b"".join(v.detach().cpu().numpy().tobytes() for v in b.params.values())
            ).hexdigest()
            for b in group
        ]

    def check():
        dig = fingerprint()
        assert len(set(dig)) == 3 and all(z == dig for z in comm.all_gather(dig))
        return dig

    initial = check()
    if importing:
        assert initial==saved_digests
        atomic(out/"fork.json",dict(round=r,questions=q,digests=initial,sha256=meta['fork'],source="H0" if is_h else "V6"))
        atomic(out/"evals.jsonl","".join(json.dumps(x)+"\n" for x in history))
        print("INA_FORK",r,q,meta["fork"],flush=True)
    if resume:
        assert initial == saved_digests
        if previous and U==8:
            assert r==3 and q==180 and not pending and len(history)==1
        if previous and state_meta_old:
            from omega_release import archive_boundary
            archive_boundary(out,resume,previous,meta,r,q,initial)
        atomic(out/"resume.json",dict(round=r,questions=q,digests=initial))
    router.publish(r)
    print(
        "INA_READY",
        comm.rank,
        r,
        q,
        router.counts(),
        bool(resume),
        [x[:10] for x in initial],
        flush=True,
    )

    def save():
        dig = check()
        rng = comm.all_gather(
            dict(
                calls=router.counts(),
                python=random.getstate(),
                numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            )
        )
        if comm.is_main:
            name = f"round-{r:06d}.pt"
            data = [
                dict(adapter=b.adapter_state(), optimizer=b.opt.state_dict())
                for b in group
            ]
            state = dict(meta=meta,actors=data,memory=memory,stale=stale,
                         rng=rng,round=r,questions=q,version=r,evals=history,pending=pending,digests=dig)
            if arm in ('H4','F3'):state['stage_ref']=stage_ref
            mirror.save(name,state)
            print("INA_SAVE", r, q, [z["calls"] for z in rng], pending, flush=True)
        comm.barrier()

    def evaluate_agents():
        mirror.flush()
        before = router.counts()
        scores = {}
        for label in ("C" if special else "ABC" if r else "A"):
            i="ABC".index(label)
            router.select(i)
            with sp.evaluation(policy.backend,i,comm.rank):
                dest = out / "assess" / f"q{q:06d}" / label
                if comm.is_main:
                    dest.mkdir(parents=True, exist_ok=True)
                    (dest / "evals.jsonl").unlink(missing_ok=True)
                scores[label] = evaluate(
                    env,
                    policy,
                    comm,
                    list(sizes),
                    env.solver_max_tokens,
                    dest,
                    r,
                    q,
                    limit=cfg.run.eval_limit,
                )
                assert all(
                    scores[label][k]["total"] == (cfg.run.eval_limit or n)
                    for k, n in sizes.items()
                )
                if "test" in sizes:
                    scores[label] = scores[label]["test"]
        assert router.counts() == before
        if not r and not special:
            scores = dict.fromkeys("ABC", scores["A"])
        row = dict(
            round=r,
            questions=q,
            agents=scores,
            mean_accuracy=(
                sum(x["correct"] / x["total"] for x in scores.values()) / len(scores)
                if "test" in sizes
                else {
                    k: sum(x[k]["correct"] / x[k]["total"] for x in scores.values()) / len(scores)
                    for k in sizes
                }
            ),
        )
        return row

    def assess():
        nonlocal pending
        tic=time.monotonic()
        row=evaluate_agents()
        row.update(eval_preemptions=policy.backend.check_preemption(),eval_max_seqs=U,
                   sec=time.monotonic()-tic)
        if not r:
            sig=zero_signature(out)
            if not formal:
                assert evaluate_agents()=={k:v for k,v in row.items() if k in ("round","questions","agents","mean_accuracy")}
                assert zero_signature(out)==sig
            atomic(out/"zero.json",sig)
        history.append(row)
        if comm.is_main:
            atomic(out / "evals.jsonl", "".join(json.dumps(x) + "\n" for x in history))
            print("INA_EVAL", row, flush=True)
        pending = False
        save()

    if importing:
        save()
        mirror.flush()
    if previous:
        # Install the new manifest only after both checkpoint copies are durable.
        save()
        mirror.flush()
        atomic(out/"config.json",meta)
    if pending:
        assess()
    def pin_if_due():
        if not (is_h and formal and not pending): return
        if (r in f4.PINS if slow else r%100==0 if graph_h or final else (r in (300,500) or (r==0 if omega_h else r==higher.WARM and arm=="H0"))):
            mirror.flush()
            higher.pin(out,r,meta)
    def validate_inline():
        if not ((graph_h or final) and formal):return
        from native_check import check, verify
        for step in meta['acceptance_rounds']:
            if r<step:continue
            record=out/'acceptance'/f'r{step}.json'
            if record.exists():
                status=json.loads(record.read_text())
                assert status['arm']==arm and status['groups']==step*60 and status['sources']==meta['sources']
                continue
            assert r==step,'missing earlier acceptance record'
            mirror.flush()
            status=check(out,bench,arm,inline_round=step)
            status['included_in_budget']=True
            atomic(record,status)
            print('INA_ACCEPTED',r,q,status['trial_qph'],flush=True)
        if r==1:
            mirror.flush()
            verify(out,1)
    pin_if_due()
    validate_inline()
    while q < budget and (not limit or r < limit):
        if any(comm.all_gather(stopping)):
            save()
            break
        if graph_h: torch.cuda.reset_peak_memory_stats()
        tic = time.monotonic()
        args = (policy, env, comm, r + 1, router.select, budget - q)
        updates=[None]*3
        active=higher.active(arm,r+1,not formal) if is_h else (True,True,True)
        if arm in f3.ARMS:
            stage_ref=f3.prepare(group[1],r,stage_ref)
        if arm=="H4":
            if higher.boundary(r,formal): stage_ref=group[1].adapter_state()
            assert stage_ref is not None
            if higher.boundary(r,formal) or not hasattr(group[1],"stage_anchor"):
                group[1].stage_anchor={k:v.to("cuda") for k,v in stage_ref.items()}
            group[1].stage_beta=higher.BETA
        frozen={i:higher.state_digest(b) for i,b in enumerate(group) if not active[i] and (not formal or (slow and f4.boundary(r+1)))}
        opening=slow and active[1] and f4.boundary(r+1)
        if opening:before_b=higher.state_digest(group[1])
        def update(i,rows):
            assert updates[i] is None
            b=group[i]
            b.model.set_adapter(names[i])
            assert all(v.requires_grad for v in b.params.values())
            train = b.accumulate(rows)
            norm = b.step(comm)
            assert math.isfinite(norm) and all(
                map(math.isfinite, b.last_role_norms.values())
            )
            updates[i]=dict(norm=norm, roles=b.last_role_norms.copy(), local=train)
        def progress(rows,held):
            from seven import progress_update
            group[2].model.set_adapter(names[2])
            return progress_update(group[2],held,lambda:update(2,rows))
        samples,stats=cycle(*args,memory,arm,trial=not formal,progress=progress)
        if arm in oe.ARMS or omega_h or graph_h or final:
            stats["stream"] = policy.backend.stream_stats
            policy.backend.stream_stats = []
            assert [x["groups"] for x in stats["stream"]]==[12,48]
            if arm in oe.ARMS: stats["edit_loss"]="choice"
        stats["train_preemptions"]=policy.backend.check_preemption()
        n = stats["unique"]
        assert (
            len(samples) == 3
            and n == 60
            and n <= budget - q
            and stats["solver_samples"] == 8 * n
        )
        assert all(x == n for x in comm.all_gather(n))
        gen = time.monotonic() - tic
        for i in range(3):
            if not active[i]:
                updates[i]=dict(norm=0.,roles={},frozen=True,local={})
            elif updates[i] is None:update(i,samples[i])
        if graph_h or final:
            stats["cuda_peak_allocated"]=torch.cuda.max_memory_allocated()
            stats["cuda_peak_reserved"]=torch.cuda.max_memory_reserved()
            stats["cuda_free"]=torch.cuda.mem_get_info()[0]
            if graph_h and r==9 and arm in higher.FEEDBACK:
                assert stats["channels"]["feedback_cells"]==48 and stats["channels"]["feedback_source_round"]==1
        if is_h:
            for i,digest in frozen.items():assert higher.state_digest(group[i])==digest
            stats["h_active"]=list(active)
            stats["h_frozen"]=frozen
            stats["h_D"]=sum(stats["future"])/12
            start=0 if graph_h or omega_h or final else higher.WARM
            stats["h_stage"]=((r-start)//20 if formal and r>=start else -1)
        if arm in f3.ARMS:
            stats["h_stage"]=r//f3.CYCLE
            stats["b_stage_beta"]=getattr(group[1],'stage_beta',0.)
            b_local=updates[1]['local']
            assert ('stage_kl' in b_local)==(r%f3.CYCLE>=f3.OPEN and b_local['tokens']>0)
        if slow:
            assert bool(updates[1].get('frozen'))== (not active[1])
            stats['f4']=f4.summary(stats,bench,r+1)
            if opening:
                assert higher.state_digest(group[1])!=before_b
                stats['f4']['resumed_update_verified']=True
            if frozen:stats['f4']['freeze_verified']=True
        stale = (
            stale + 1
            if not any(b["norm"] for b in updates) or not stats["mixed"]
            else 0
        )
        stats["no_signal_streak"] = stale
        train_sec = time.monotonic() - tic - gen
        r += 1
        old = q
        q += n
        router.publish(r)
        times = comm.all_gather(
            dict(
                updates=updates,
                generate=gen,
                train=train_sec,
                sec=time.monotonic() - tic,
                peak_mib=torch.cuda.max_memory_allocated() // 1048576,
                calls=router.counts(),
            )
        )
        sec = max(x["sec"] for x in times)
        row = dict(
            stats,
            round=r,
            questions=q,
            version=r,
            ranks=times,
            qph=3600 * n / sec,
            valid_rate=1 - stats["invalid"] / max(stats["proposals"], 1),
        )
        if comm.is_main:
            atomic(out / "rounds" / f"round-{r:06d}.json", row)
            print(
                "INA_ROUND",
                r,
                q,
                n,
                stats["mode"],
                [round(z["norm"], 6) for z in updates],
                round(sec, 2),
                flush=True,
            )
        pending = (
            old // 1024 != q // 1024
            or q == budget
            or (not formal and r == limit and r >= 2)
        )
        halted = any(comm.all_gather(stopping))
        if stale >= 8:
            save()
            raise RuntimeError("eight consecutive rounds without usable signal")
        if (
            pending
            or (slow and r in f4.PINS)
            or r % cfg.run.save_every == 0
            or halted
            or r == limit
            or (formal and r <= 6)
            or r in meta.get("acceptance_rounds",[])
        ):
            save()
        if pending:
            assess()
        pin_if_due()
        if r in (1,3,10):validate_inline()
        if halted:
            break
    comm.barrier()
    mirror.close()
    policy.close()
    if q == budget and comm.is_main:
        atomic(out / "DONE", dict(round=r, questions=q))
    print("INA_EXIT", comm.rank, r, q, flush=True)
    comm.barrier()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
