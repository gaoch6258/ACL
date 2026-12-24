import os, sys

if (
    len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 1
    or int(os.getenv("WORLD_SIZE", 1)) != 1
):
    raise RuntimeError("Select exactly one GPU with launch_ina.sh")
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
from rsi.policy.policy import Policy
from rsi.policy.learner import Learner
import set_env as tasks
import set_p0
from set_cycle import cycle, plan, initial as make_initial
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
    torch.manual_seed(17)
    a = Learner(cfg.policy, cfg.propose.temperature)
    group = [a]
    for i in [1, 2]:
        torch.manual_seed(17 + i)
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
        self.be.seed = 17 + i + 10000 * self.comm.rank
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


def main():
    scoped = os.getenv("INA_FIELD") == "1"
    if scoped:
        from rsi.policy.vllm_qwen3 import register
        from field_base import BasePolicy, BaseKnights
        from rsi.train.local_ckpt import LocalMirror
        cache = Path(os.environ["RSI_NODE_CACHE"])
        register()
    large = scoped and Path(os.environ["INA_MODEL"]).name == "Qwen3-8B-Base"
    stage, limit, path = sys.argv[1:]
    limit = int(limit)
    out = Path(path)
    assert stage in ("formal", "trial")
    bench = os.getenv("INA_BENCH", "crux")
    assert bench in tasks.SIZES
    scheme = os.getenv("INA_SCHEME", "independent")
    assert scheme in ("independent", "window")
    window = scheme == "window"
    import omega_lineage
    from family import variant
    arm = variant()
    if arm:
        assert window and scoped and bench in ("erdos","omega6") and __debug__
    budget = 29997 if window else 30000
    memory = Memory()
    stale = 0
    frontier = None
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
            ("name=family-"+arm+"-" if arm else "name=scale8-" if large else "name=scale-" if scoped else "name=set-") + bench + "-" + scheme + "-" + stage,
            "policy.model=" + str(Path(os.environ["INA_MODEL"]).resolve()),
            "solve.probes=[]",
            "policy.updates_per_round=1",
            "policy.train_token_budget=3072" if large else "policy.train_token_budget=4096" if scoped else "policy.train_token_budget=6144",
            "policy.dtype=bf16",
            "policy.sleep_between_phases=false",
            "policy.gpu_memory_utilization=0.41",
            "policy.prefix_caching=true",
            "policy.gradient_checkpointing=true" if large else "policy.gradient_checkpointing=false",
            "policy.lr=0.00001",
            f"run.question_budget={budget}",
            "run.seed=17",
            "run.eval_every_questions=1024",
            "run.save_every=" + ("4" if formal and scoped else "12" if formal else "2"),
            "run.eval_limit=" + ("0" if formal else "8"),
        ],
    )
    pc = cfg.policy
    assert pc.role_balance and (pc.lora_rank, pc.lora_alpha) == (16, 32)
    data = str(cache / cfg.env.data_dir) if scoped else cfg.env.data_dir
    env = BaseKnights(data_dir=data) if scoped and bench == "knights" else tasks.create(bench, data)
    if scoped:
        assert pc.model == str(cache / "models" / ("Qwen3-8B-Base" if large else "Qwen3-4B-Base"))
        print("INA_LOCAL", pc.model, data, sys.executable, flush=True)
    if window:
        frontier = make_initial(env)
    sizes = tasks.SIZES[bench]
    assert all(len(env.holdout(k)) == n for k, n in sizes.items())
    meta = dict(
        sources={
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                "set_run.py",
                "set_p0.py",
                "set_env.py",
                "set_memory.py",
                "set_cycle.py",
                "set_credit.py",
                "set_prompts.py",
                "rsi/envs/set_tasks.py",
                "rsi/envs/env30.py",
                "ina_core.py",
                "ina_tasks.py",
                "rsi/envs/ina_crux.py",
                "rsi/envs/ina_knights.py",
                "rsi/envs/omega.py",
            )
        },
        config=cfg.to_dict(),
        seeds=[17, 18, 19],
        world=comm.world,
        core_sha=hashlib.sha256(
            Path(cycle.__code__.co_filename).read_bytes()
        ).hexdigest(),
    )
    if scoped:
        for f in ("omega_coverage.py","scale_proposals.py","field_syntax.py","field_env.py","field_base.py","field_budget.py"):
            meta["sources"][f] = hashlib.sha256(Path(f).read_bytes()).hexdigest()
    if arm:
        meta["family_arm"] = arm
        meta["sources"]["math_variants.py"] = hashlib.sha256(Path("math_variants.py").read_bytes()).hexdigest()
        meta["sources"]["family.py"] = hashlib.sha256(Path("family.py").read_bytes()).hexdigest()
        meta["eval_max_seqs"] = 24
        meta["sources"]["omega_lineage.py"] = hashlib.sha256(Path("omega_lineage.py").read_bytes()).hexdigest()
    parent = set_p0.lineage(meta, bench, scheme)
    offset = meta.get("continuation", {}).get("round", 0)
    warm = meta.get("initialization")
    if not formal:
        limit += offset
    ck = out / "ckpt"
    latest = ck / "LATEST"
    if comm.is_main:
        if (out / "config.json").exists():
            assert json.loads((out / "config.json").read_text()) == meta
        else:
            atomic(out / "config.json", meta)
    group = actors(cfg)
    policy = (BasePolicy if scoped else Policy)(pc, seed=17 + comm.rank, learner=group[0])
    if scoped:
        policy.backend.eos_ids = [151645, 151643]
        mirror = LocalMirror(out, cache/"ckpt", 3)
    router = Router(group, policy, comm)
    r = q = 0
    history = []
    pending = True
    resume = mirror.resume_path() if scoped else comm.broadcast(latest.read_text().strip() if latest.exists() else None)
    if resume or parent:
        if resume:
            state = torch.load(resume if scoped else ck / resume, map_location="cpu", weights_only=False)
            assert state["meta"] == meta
        else:
            state = set_p0.restore_trip(parent, meta, out)
            atomic(out / "evals.jsonl", "".join(json.dumps(x) + "\n" for x in state["evals"]))
        assert len(state["actors"]) == 3
        r, q, history, pending = map(
            state.get, ["round", "questions", "evals", "pending"]
        )
        assert r == state["version"]
        memory = state["memory"]
        stale = state["stale"]
        frontier = state["frontier"]
        assert plan(window, r) == q
        if window:
            assert len(frontier) == (1 if r == 0 else min(2, (budget - q) // 27))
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
        del state
    else:
        if warm:
            expected_digest = set_p0.initialize(group, names, warm["sha256"])
        random.seed(17 + comm.rank)
        np.random.seed(17 + comm.rank)
        torch.manual_seed(17 + comm.rank)

    def fingerprint():
        return [
            hashlib.sha256(
                b"".join(v.detach().cpu().numpy().tobytes() for v in b.params.values())
            ).hexdigest()
            for b in group
        ]

    def check():
        dig = fingerprint()
        assert len(set(dig)) == (1 if warm and r == 0 else 3) and all(z == dig for z in comm.all_gather(dig))
        return dig

    initial = check()
    if resume or parent:
        assert initial == saved_digests
        if scoped:
            atomic(out / "resume.json", dict(round=r, questions=q, digests=initial))
    elif warm:
        assert initial == [expected_digest] * 3
    router.publish(r)
    print(
        "INA_READY",
        comm.rank,
        r,
        q,
        router.counts(),
        bool(resume or parent),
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
            state = dict(meta=meta,actors=data,frontier=frontier,memory=memory,stale=stale,
                         rng=rng,round=r,questions=q,version=r,evals=history,pending=pending,digests=dig)
            if scoped:
                mirror.save(name, state)
            else:
                atomic(ck / name, state, True)
                atomic(latest, name)
                for f in sorted(ck.glob("round-*.pt"))[:-3]:
                    f.unlink()
            print("INA_SAVE", r, q, [z["calls"] for z in rng], pending, flush=True)
        comm.barrier()

    def evaluate_agents():
        if scoped:
            mirror.flush()
        before = router.counts()
        scores = {}
        for i, label in enumerate("ABC" if r else "A"):
            router.select(i)
            policy.backend.calls = 0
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
            policy.backend.calls = before[i]
        assert router.counts() == before
        if not r:
            scores = dict.fromkeys("ABC", scores["A"])
        row = dict(
            round=r,
            questions=q,
            agents=scores,
            mean_accuracy=(
                sum(x["correct"] / x["total"] for x in scores.values()) / 3
                if "test" in sizes
                else {
                    k: sum(x[k]["correct"] / x[k]["total"] for x in scores.values()) / 3
                    for k in sizes
                }
            ),
        )
        return row

    def assess():
        nonlocal pending
        if arm:
            with omega_lineage.eval_only(policy) as info:
                row = evaluate_agents()
            row.update(info)
        else:
            row = evaluate_agents()
        history.append(row)
        if comm.is_main:
            atomic(out / "evals.jsonl", "".join(json.dumps(x) + "\n" for x in history))
            print("INA_EVAL", row, flush=True)
        pending = False
        save()

    if pending:
        assess()
    while q < budget and (not limit or r < limit):
        if any(comm.all_gather(stopping)):
            save()
            break
        tic = time.monotonic()
        args = (policy, env, comm, r + 1, router.select, budget - q)
        sched,=policy.backend.llm.llm_engine.scheduler
        pre=sched.num_cumulative_preemption
        samples, stats = cycle(*args, frontier, memory, scoped=scoped)
        stats["train_preemptions"]=sched.num_cumulative_preemption-pre
        frontier = stats["next_frontier"]
        n = stats["unique"]
        assert (
            len(samples) == 3
            and n == plan(window, r + 1) - q
            and n <= budget - q
            and stats["solver_samples"] == 8 * n
        )
        assert all(x == n for x in comm.all_gather(n))
        gen = time.monotonic() - tic
        updates = []
        for i, b in enumerate(group):
            b.model.set_adapter(names[i])
            assert all(v.requires_grad for v in b.params.values())
            train = b.accumulate(samples[i])
            norm = b.step(comm)
            assert math.isfinite(norm) and all(
                map(math.isfinite, b.last_role_norms.values())
            )
            updates.append(dict(norm=norm, roles=b.last_role_norms.copy(), local=train))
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
            or r % cfg.run.save_every == 0
            or halted
            or r == limit
            or (formal and r <= offset + 6)
        ):
            save()
        if pending:
            assess()
        if halted:
            break
    comm.barrier()
    if scoped:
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
