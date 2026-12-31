"""Entry point: python -m rsi.train.run --config cfg.yaml --out DIR [key=value ...]

Under torchrun every process binds to one GPU before CUDA initialises, so each rank can
host its own vLLM engine next to its training copy.
"""
from __future__ import annotations

import os

if 'LOCAL_RANK' in os.environ and os.environ.get('RSI_BIND_GPU', '1') == '1':
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = visible.split(',') if visible else [str(i) for i in range(64)]
    os.environ['CUDA_VISIBLE_DEVICES'] = devices[int(os.environ['LOCAL_RANK'])]

import argparse
import json
import signal
import sys
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--refresh-holdout', action='store_true',
                    help='evaluate the base policy and the restored checkpoint on the current holdout')
    ap.add_argument('overrides', nargs='*')
    a = ap.parse_args(argv)

    from rsi.core import config as config_mod
    cfg = config_mod.load(a.config, a.overrides)

    from rsi.core.comm import Comm
    from rsi.envs import make_env
    from rsi.eval.holdout import evaluate
    from rsi.policy.learner import Learner
    from rsi.policy.policy import Policy
    from rsi.train.trainer import Trainer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    comm = Comm()
    if comm.is_main and not a.eval_only:
        (out / 'config.json').write_text(json.dumps(cfg.to_dict(), indent=2))
    if cfg.env.options.get("field_a"):
        from field_env import ENVS
        from rsi.policy.vllm_qwen3 import register
        if os.getenv("FIELD_EXPECTED_UUID"):
            import torch
            assert torch.cuda.device_count()==1
            expected=os.environ["FIELD_EXPECTED_UUID"].lower().removeprefix("gpu-")
            actual=str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            if actual!=expected:
                raise RuntimeError(f"GPU mismatch: {actual} != {expected}")
        register()
        data_dir = cfg.env.data_dir
        if cfg.env.options.get("q3base") and os.getenv("RSI_NODE_CACHE"):
            data_dir = str(Path(os.environ["RSI_NODE_CACHE"]) / data_dir)
        env=ENVS[cfg.env.name](cfg.env.family,data_dir)
        if cfg.env.options.get("q3base"):
            from field_base import BasePolicy as Policy, BaseKnights
            if cfg.env.name=="knights":
                env=BaseKnights(cfg.env.family,data_dir)
        else:
            from rsi.policy.policy import FieldPolicy as Policy
    else:
        env = make_env(cfg.env.name, cfg.env.family, cfg.env.data_dir, **cfg.env.options)
    # Seed the trainable LoRA matrices before constructing the generation backend.
    import torch
    torch.manual_seed(cfg.run.seed)
    pcfg = cfg.policy
    if cfg.env.options.get("q3base") and os.getenv("RSI_NODE_CACHE"):
        from dataclasses import replace
        cache = Path(os.environ["RSI_NODE_CACHE"])
        pcfg = replace(pcfg, model=str(cache/"models"/Path(pcfg.model).name))
        print("RSI_LOCAL", pcfg.model, env.data_dir, sys.executable, flush=True)
    policy = Policy(pcfg, seed=cfg.run.seed + comm.rank, learner=Learner(pcfg, cfg.propose.temperature))
    if cfg.env.options.get("q3base"):
        policy.backend.eos_ids=[151645,151643]
    trainer = Trainer(cfg, env, policy, comm, out)
    max_tokens = trainer.max_tokens
    splits = cfg.run.eval_splits or list(env.holdout_splits)
    eval_comm, eval_out = comm, out
    eval_out.mkdir(parents=True, exist_ok=True)
    needs_base = a.refresh_holdout and (out / 'ckpt' / 'LATEST').exists()
    if needs_base:
        policy.sync()
        evaluate(env, policy, eval_comm, splits, max_tokens, eval_out, 0, 0, limit=cfg.run.eval_limit)
    resumed = trainer.resume()
    if resumed and cfg.env.options.get("field_a"):
        (out/"field_resume").write_text(str(trainer.round))
    if not resumed:
        policy.sync()
    print(f'RSI_READY rank={comm.rank} model={pcfg.model} round={trainer.round} questions={trainer.questions} resumed={resumed}', flush=True)

    if a.eval_only or (a.refresh_holdout and resumed):
        evaluate(env, policy, eval_comm, splits, max_tokens, eval_out, trainer.round, trainer.questions, limit=cfg.run.eval_limit)
    if a.eval_only:
        policy.close()
        return

    def assess():
        if cfg.run.archive_evals and comm.is_main:
            folder = out / 'evaluated'
            folder.mkdir(exist_ok=True)
            target = folder / f'q{trainer.questions:06d}.pt'
            # Recoverable optimizer states rotate independently of evaluated adapters.
            if trainer.questions and not target.exists():
                tmp = target.with_suffix('.tmp')
                torch.save(dict(questions=trainer.questions, round=trainer.round,
                                adapter=policy.learner.adapter_state()), tmp)
                os.replace(tmp, target)
        scores = evaluate(env, policy, eval_comm, splits, max_tokens, eval_out, trainer.round,
                          trainer.questions, limit=cfg.run.eval_limit, archive=cfg.run.archive_evals)
        if comm.is_main:
            print('RSI_EVAL', trainer.questions, json.dumps(scores), flush=True)
        if cfg.run.archive_evals and comm.is_main:
            (folder / f'q{trainer.questions:06d}.done').write_text(json.dumps(scores))

    stop = {'flag': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    every = cfg.run.eval_every_questions or 0          # 0 / None turns periodic evaluation off
    next_eval = (trainer.questions // every + 1) * every if every else None
    pending_resume = out / 'evaluated' / f'q{trainer.questions:06d}.pending'
    if comm.broadcast(bool(every and env.data_dir and (not resumed or (cfg.run.archive_evals and pending_resume.exists())))):
        assess()
        if comm.is_main: pending_resume.unlink(missing_ok=True)
    while trainer.questions < cfg.run.question_budget and (cfg.run.max_rounds is None or trainer.round < cfg.run.max_rounds):
        t0 = time.time()
        rec = trainer.step()
        if comm.is_main:
            print(json.dumps(dict(round=rec['round'], questions=rec['questions'], unique=rec['unique'],
                                  mixed=rec['mixed'], invalid=rec['invalid'], ideas=rec['ideas'],
                                  grad=round(rec['grad_norm'], 5), sec=round(time.time() - t0, 1),
                                  solver_tok=rec['solver_tokens'])), flush=True)
        done = trainer.questions >= cfg.run.question_budget
        due = every and env.data_dir and (trainer.questions >= next_eval or done)
        if due and cfg.run.archive_evals and comm.is_main:
            pending = out / 'evaluated' / f'q{trainer.questions:06d}.pending'
            pending.touch()
        stop['flag'] = any(comm.all_gather(stop['flag']))
        if trainer.round % cfg.run.save_every == 0 or done or stop['flag'] or (due and cfg.run.archive_evals):
            trainer.save()
        if due:
            if trainer.mirror:
                trainer.mirror.flush()
            assess()
            if cfg.run.archive_evals and comm.is_main:
                pending.unlink(missing_ok=True)
            next_eval = (trainer.questions // every + 1) * every
        if stop['flag']:
            print('RSI_STOPPED_ON_SIGNAL', flush=True)
            break
    if trainer.mirror:
        trainer.mirror.close()
    policy.close()
    if comm.is_main and trainer.questions >= cfg.run.question_budget:
        (out / 'DONE').write_text(json.dumps(dict(round=trainer.round, questions=trainer.questions)))


if __name__ == '__main__':
    sys.exit(main())
