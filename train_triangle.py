"""Single-device formal triangular training with in-run checks."""

import os, sys, math, time, json, random, hashlib
from importlib.metadata import version
from pathlib import Path
import native_run as common
from native_run import (
    atomic,
    torch,
    np,
    BasePolicy,
    Learner,
    Comm,
    load,
    LocalMirror,
    evaluate,
)
from rsi.train.local_ckpt import sha, latest

from triangle_cycle import cycle, labels, steps, widths
from set_memory import Memory
from set_env import create, SIZES
from field_base import BaseKnights
from collections import Counter
import final_four as f4, higher, copy, shutil


class Metered(BasePolicy):
    def generate(self, gens):
        start = time.monotonic()
        outputs = super().generate(gens)
        lengths = [len(self.encode(g.prompt)) for g in gens]
        self.meters.setdefault(self.phase, Counter()).update(
            prompts=len(gens),
            input=sum(lengths),
            expanded_input=sum(x * g.n for x, g in zip(lengths, gens)),
            samples=sum(map(len, outputs)),
            output=sum(len(a[0]) for batch in outputs for a in batch),
            truncated=sum(a[2] for batch in outputs for a in batch),
            sec=time.monotonic() - start,
        )
        return outputs


def actors(cfg):
    torch.manual_seed(17)
    a = Learner(cfg.policy, cfg.propose.temperature)
    group = [a]
    for i in range(1, len(names)):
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
    assert len({id(v) for b in group for v in b.params.values()}) == len(names) * len(
        a.params
    )
    a.model.set_adapter("default")
    return group


class Router:
    def __init__(self, group, policy, comm):
        self.group, self.policy, self.comm = group, policy, comm
        self.be = policy.backend
        self.calls = [0] * len(names)
        self.active = None

    def counts(self):
        if self.active is not None:
            self.calls[self.active] = self.be.calls
        return self.calls.copy()

    def select(self, i):
        assert i in range(len(names))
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
            self.be.load_adapter(str(dest), len(names) * version + i)
            requests.append(self.be.lora)
        self.comm.barrier()
        self.policy.version = version
        self.requests = requests
        self.select(0)
        if version >= 2:
            shutil.rmtree(self.policy._dir / f"v{version - 2}", ignore_errors=True)


def main(out):
    import faulthandler

    faulthandler.dump_traceback_later(1200, repeat=True)
    b = os.environ["INA_BENCH"]
    size = int(os.environ["INA_F_SIZE"])
    cache = Path(os.environ["RSI_NODE_CACHE"])
    assert (
        __debug__ and os.getenv("INA_NATIVE") == "1" and os.getenv("VLLM_USE_V1") == "0"
    )
    global names
    arm = os.environ["INA_ARM"]
    assert arm in ("T4", "T5", "T6") and size == 4 and b in ("crux", "erdos", "knights", "omega6")
    n = int(arm[1])
    names = ["default", "agentB", "agentC"] + [
        "agent" + chr(65 + i) for i in range(3, n)
    ]
    width = sum(widths(n))
    budget = 500 * width
    formal = True
    large = graph_h = False
    bench = b
    stage = "formal"
    vs = {
        k: version(k).split("+")[0] for k in ("torch", "vllm", "peft", "transformers")
    }
    assert vs == dict(
        torch="2.6.0", vllm="0.8.5.post1", peft="0.14.0", transformers="4.51.1"
    ), vs
    import vllm
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    assert Qwen3ForCausalLM.__module__ == "vllm.model_executor.models.qwen3"
    assert Path(vllm.__file__).resolve().is_relative_to(cache.resolve())
    assert "rsi.policy.vllm_qwen3" not in sys.modules
    comm = Comm()
    assert comm.world == 1 and torch.cuda.device_count() == 1
    assert (
        str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").lower()
        == os.environ["INA_EXPECTED_UUID"][4:].lower()
    )
    model = cache / "models" / f"Qwen3-{size}B-Base"
    cfg = load(
        f"configs/mt_o1_{bench}.yaml",
        [
            "name=native-" + arm + "-" + bench + "-" + stage,
            "policy.model=" + str(Path(os.environ["INA_MODEL"]).resolve()),
            "solve.probes=[]",
            "policy.updates_per_round=1",
            "policy.train_token_budget=3072"
            if large or graph_h
            else "policy.train_token_budget=4096",
            "policy.dtype=bf16",
            "policy.sleep_between_phases=false",
            "policy.gpu_memory_utilization=0.68"
            if graph_h
            else "policy.gpu_memory_utilization=0.50"
            if large
            else "policy.gpu_memory_utilization=0.44",
            "policy.prefix_caching=false",
            "policy.gradient_checkpointing=true"
            if large or graph_h
            else "policy.gradient_checkpointing=false",
            "policy.lr=0.00001",
            f"run.question_budget={budget}",
            "run.seed=17",
            "run.eval_every_questions=1024",
            "run.save_every=4",
            "run.eval_limit=" + ("0" if formal else "32"),
        ],
    )
    pc = cfg.policy
    assert pc.role_balance and (pc.lora_rank, pc.lora_alpha) == (16, 32)
    data = str(cache / cfg.env.data_dir)
    env = BaseKnights(data_dir=data) if b == "knights" else create(bench, data)
    assert pc.model == str(
        (cache / "models" / ("Qwen3-8B-Base" if large else "Qwen3-4B-Base")).resolve()
    )
    split = "test_in" if b == "omega6" else "test"
    test_size = SIZES[b][split]
    if b == "erdos":
        assert (
            sha(Path(data) / "test.jsonl")
            == "4e4cba90d7d5fbb35bb6f3916a43a31363b134b04043fb09a274043fe0feb4e8"
        )
    assert len(env.holdout(split)) == test_size
    tags = labels(n)
    sources = {
        str(p): sha(p) for p in [*Path("rsi").rglob("*.py"), *Path(".").glob("*.py")]
    }
    meta = dict(
        arm=arm,
        size=size,
        bench=b,
        versions=vs,
        sources=sources,
        labels=tags,
        revision="triangle01",
        test_size=test_size,
        stage_groups=widths(n),
        config=cfg.to_dict(),
        train_max_seqs=24,
        eval_max_seqs=24,
        groups_per_round=width,
        acceptance_rounds=[1, 3, 10],
        sampling="E3" if b in ("crux", "knights") else "standard",
        seeds=list(range(17, 17 + n)),
    )
    config = out / "config.json"
    if config.exists():
        assert json.loads(config.read_text()) == meta
    else:
        atomic(config, meta)
    group = actors(cfg)
    for i, actor in enumerate(group):
        actor.role_shares = {
            ("problem" if i == steps(n)[-1] else "answer" if i == 2 else "inspire"): 1.0
        }
        if i not in (2, steps(n)[-1]):
            actor.keep_zero_kl = True
    policy = Metered(pc, seed=17, learner=group[0])
    router = Router(group, policy, comm)
    be = policy.backend
    be.omega_stream = True
    be.stream_tokens = env.solver_max_tokens
    be.eos_ids = [151645, 151643]
    atomic(out / "capacity.json", be.capacity)
    mirror = LocalMirror(out, cache / "ckpt", 3)
    r = q = stale = 0
    counts = [0] * n
    elapsed = 0.0
    history = []
    memory = Memory()
    pending = True
    resume = mirror.resume_path()
    if resume:
        z = torch.load(resume, map_location="cpu", weights_only=False)
        assert z["meta"] == meta
        for actor, state in zip(group, z["actors"], strict=True):
            assert actor.params.keys() == state["adapter"].keys()
            actor.load_state(state["adapter"], state["optimizer"])
        r, q, stale, counts, elapsed, history, pending, memory = [
            z[k]
            for k in (
                "round",
                "questions",
                "stale",
                "steps",
                "elapsed",
                "evals",
                "pending",
                "memory",
            )
        ]
        router.calls = z["calls"]
        random.setstate(z["py"])
        np.random.set_state(z["np"])
        torch.set_rng_state(z["cpu"])
        torch.cuda.set_rng_state(z["gpu"])
        del z
        assert q == r * width and stale < 8
    else:
        assert not (out / "rounds").exists()
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
    router.publish(r)

    def save():
        mirror.save(
            f"round-{r:06d}.pt",
            dict(
                meta=meta,
                memory=memory,
                version=r,
                actors=[
                    dict(adapter=a.adapter_state(), optimizer=a.opt.state_dict())
                    for a in group
                ],
                round=r,
                questions=q,
                stale=stale,
                steps=counts,
                elapsed=elapsed,
                evals=history,
                pending=pending,
                calls=router.counts(),
                py=random.getstate(),
                np=np.random.get_state(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
        )

    def verify():
        mirror.flush()
        name = latest(mirror.remote)
        assert name == latest(mirror.local) == f"round-{r:06d}.pt"
        return (mirror.remote / (name + ".sha256")).read_text().strip()

    def pin():
        if (r not in f4.PINS and r != 30000 // width) or pending:
            return
        digest = verify()
        src = mirror.remote / latest(mirror.remote)
        path = out / "pins" / f"r{r}"
        path.mkdir(parents=True, exist_ok=True)
        tmp = path / "state.tmp"
        tmp.unlink(missing_ok=True)
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        assert sha(tmp) == digest
        os.replace(tmp, path / "state.pt")
        atomic(
            path / "READY.json",
            dict(round=r, questions=q, sha256=digest, bench=b, arm=arm),
        )

    def assess():
        nonlocal pending
        verify()
        begin = time.monotonic()
        calls = router.counts()
        router.select(2)
        be.calls = 0
        policy.phase = "C/eval"
        policy.meters = {}
        dest = out / "assess" / f"q{q:06d}" / "C"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "evals.jsonl").unlink(missing_ok=True)
        results = evaluate(
            env, policy, comm, [split], env.solver_max_tokens, dest, r, q, archive=True
        )
        score = results[split]
        if b == "omega6":
            families = {f: results[f + "_" + split] for f in env.families}
            assert len(families) == 6 and all(v["total"] == 100 for v in families.values())
            assert sum(v["correct"] for v in families.values()) == score["correct"]
            score = dict(score, families=families)
        be.calls = calls[2]
        assert router.counts() == calls and score["total"] == test_size
        row = dict(
            round=r,
            questions=q,
            c_groups=48 * r,
            agents={"C": score},
            eval_max_seqs=24,
            tokens=policy.meters,
            eval_preemptions=be.check_preemption(),
            sec=time.monotonic() - begin,
        )
        if not r:
            atomic(out / "zero.json", common.zero_signature(out))
        history.append(row)
        atomic(out / "evals.jsonl", "".join(json.dumps(h) + "\n" for h in history))
        pending = False
        print("TRIANGLE_EVAL", row, flush=True)
        save()
        verify()

    if not resume:
        save()
    if pending:
        assess()
    pin()
    cut = 30000 // width

    def stopping():
        return common.stopping or (out.parent / "HOLD").exists()

    while r < 500 and not stopping():
        begin = time.monotonic()
        faulthandler.dump_traceback_later(1200, repeat=True)
        idx = r + 1
        gate = idx in (1, 3, 10)
        audit = gate or f4.boundary(idx)
        active = [i in (0, 2) or f4.update_b(idx) for i in range(n)]
        before = [higher.state_digest(a) for a in group] if audit else []
        torch.cuda.reset_peak_memory_stats()
        policy.meters = {}
        samples, stats = cycle(policy, env, idx, router.select, memory, n)
        stream = be.stream_stats
        be.stream_stats = []
        assert [x["groups"] for x in stream] == widths(n) and all(
            0 < x["peak"] <= 24 for x in stream
        )
        assert stats["solver_samples"] == 8 * width and len(samples[2]) == 384
        pre = be.check_preemption()
        gen = time.monotonic() - begin
        updates = {}
        for i, a in enumerate(group):
            norm = 0.0
            local = {}
            if active[i]:
                a.model.set_adapter(names[i])
                assert all(v.requires_grad for v in a.params.values())
                local = a.accumulate(samples[i])
                norm = a.step(comm)
                assert math.isfinite(norm) and all(
                    math.isfinite(z) for z in a.last_role_norms.values()
                )
                counts[i] += int(norm > 0)
            updates[tags[i]] = dict(
                active=active[i],
                norm=norm,
                steps=counts[i],
                local=local,
                samples=len(samples[i]),
            )
            if audit:
                changed = higher.state_digest(a) != before[i]
                assert changed == bool(norm)
                updates[tags[i]]["changed"] = changed
        stale = 0 if updates["C"]["norm"] else stale + 1
        r = idx
        q = r * width
        router.publish(r)
        dt = time.monotonic() - begin
        elapsed += dt
        stats.update(
            round=r,
            questions=q,
            c_groups=48 * r,
            sec=dt,
            gen_sec=gen,
            qph=q * 3600 / elapsed,
            train_preemptions=pre,
            stream=stream,
            tokens=policy.meters,
            updates=updates,
            peak_mib=torch.cuda.max_memory_allocated() // 1048576,
            gpu_train_sec=elapsed,
            eval_sec=sum(h["sec"] for h in history),
        )
        atomic(out / "rounds" / f"round-{r:06d}.json", stats)
        pending = r in (cut, cut + 1, 500) or q // 1024 > ((r - 1) * width) // 1024
        print("TRIANGLE_TRAIN", r, q, counts, stats["qph"], flush=True)
        if audit or pending or r % 4 == 0 or r in f4.PINS or stopping() or stale >= 8:
            save()
        if gate:
            ck = verify()
            if r >= 3:
                assert counts[2] > 0
                assert (
                    stats["qph"] >= 100
                    or sum(x["tokens"] for x in stream) / sum(x["sec"] for x in stream)
                    >= 300
                )
            if r == 10:
                assert all(counts)
            atomic(
                out / "acceptance" / f"r{r}.json",
                dict(
                    groups=q,
                    coverage=stats["coverage"],
                    solver_groups=48 * r,
                    optimizer_steps=dict(zip(tags, counts)),
                    qph=stats["qph"],
                    sha256=ck,
                    train_pre=pre,
                    eval_pre=history[-1]["eval_preemptions"],
                ),
            )
        if stale >= 8:
            raise RuntimeError("C inactive for 8 rounds")
        if stopping():
            break
        if pending:
            assess()
        pin()
    if latest(mirror.local) != f"round-{r:06d}.pt":
        save()
    marker = verify()
    if q == budget and not pending:
        assert {0, cut, cut + 1, 500} <= {h["round"] for h in history}
        atomic(out / "DONE", dict(round=r, questions=q, steps=counts, sha256=marker))
    mirror.close()
    policy.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
