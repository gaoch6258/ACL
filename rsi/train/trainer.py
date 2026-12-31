"""One training round across ranks, plus checkpointing and records."""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from rsi.core.comm import Comm
from rsi.core.config import Config
from rsi.credit.tree import backprop, proposer_samples
from rsi.envs.base import Env
from rsi.policy.learner import TrainSample
from rsi.policy.policy import Policy
from rsi.propose.tree import Expander, Node
from rsi.value.scorers import count_penalty, score
from rsi.value.solve import solve
from rsi.train.baselines import mixed_roots, family_counts


class Timer:
    def __init__(self):
        self.t, self.marks = time.perf_counter(), {}

    def mark(self, name):
        now = time.perf_counter()
        self.marks[name] = round(now - self.t, 3)
        self.t = now


class Trainer:
    def __init__(self, cfg: Config, env: Env, policy: Policy, comm: Comm, out: Path):
        self.cfg, self.env, self.policy, self.comm, self.out = cfg, env, policy, comm, Path(out)
        # In Direct mode roots_per_round is GLOBAL. Each root is one optimizer group.
        self.offset = 0
        if (cfg.value.scorers != ['learnability','direct_miss'] or cfg.propose.allow_ideas
            or cfg.propose.roots_per_round != cfg.policy.updates_per_round
            or (cfg.solve.n_initial,cfg.solve.n_full) != (8,8)
            or len(cfg.solve.probes)!=1 or cfg.solve.probes[0]['name'] != 'direct'):
            raise ValueError('Expected Direct, G8 and one update per global root')
        self.round = 0
        self.questions = 0
        self.key_counts: Counter = Counter()
        self.mirror = None
        if cfg.env.options.get("q3base") and os.getenv("RSI_NODE_CACHE"):
            from rsi.train.local_ckpt import LocalMirror
            if comm.world != 1:
                raise ValueError("Local checkpoints require a single training rank")
            self.mirror = LocalMirror(self.out, Path(os.environ["RSI_NODE_CACHE"])/"ckpt",
                                      cfg.run.keep_checkpoints)
        self.max_tokens = cfg.env.solver_max_tokens or env.solver_max_tokens
        (self.out / 'rounds').mkdir(parents=True, exist_ok=True)

    # --- one round -------------------------------------------------------------------
    def step(self) -> dict:
        cfg, comm = self.cfg, self.comm
        self.round += 1
        timer = Timer()
        rng = random.Random(hash((cfg.run.seed, self.round, 0)) & 0xffffffff)
        if cfg.env.options.get("field_a"):
            from field_env import generate_round
            assert comm.world == 1
            trees,self.field_counts = generate_round(self.env,self.policy,cfg,rng,self.round,self.questions)
            global_groups=len(trees)
            self.root_families=[t.root.meta["family"] for t in trees]
        else:
            roots = [] if self.env.name == 'omega6' else [self.env.root(rng) for _ in range(cfg.propose.roots_per_round)]
            expander = Expander(cfg.propose, self.env, self.policy, rng)
            # Identical CPU plan on all ranks, partition before generation.
            size = cfg.propose.root_budget
            left = cfg.run.question_budget - self.questions
            plan = (mixed_roots(self.env, cfg, rng, self.key_counts) if self.env.name == 'omega6'
                    else [Node('root', min(size, left-i*size), 0, [], r)
                          for i, r in enumerate(roots) if left > i*size])
            global_groups = len(plan)
            assert global_groups > 0
            self.root_families = [t.root.meta.get('family') for t in plan]
            count, tail = divmod(global_groups, comm.world)
            self.offset = count * comm.rank + min(tail, comm.rank)
            trees = plan[self.offset:self.offset + count + int(comm.rank < tail)]
            expander.grow(trees)
        timer.mark('propose')

        # Update groups: trees split round-robin; a task belongs to the group of its first tree.
        k_upd = global_groups
        self._unique, self._group, self._copies = {}, {}, Counter()
        values, stats, results = {}, {}, []
        seen: set = set()
        results += self._evaluate(trees, k_upd, seen, values, stats)
        timer.mark('solve')
        keys, copies, group = list(self._unique), self._copies, self._group
        leaves = [leaf for t in trees for leaf in t.leaves() if leaf.kind == 'problem']
        previous = {k: self.key_counts[k] for k in keys}
        for leaf in leaves:
            k = leaf.task.key
            v = values[k] * count_penalty(cfg.value.count_penalty, previous[k])
            leaf.leaf_value = v / copies[k] if cfg.value.share_duplicates else v
        for t in trees:
            backprop(t, cfg.credit, cfg.value.invalid_value)
        self.key_counts.update(keys)
        timer.mark('value')

        # Training samples and their global weights.
        prop = [(a, adv) for t in trees for a, adv in proposer_samples(t, cfg.credit)]
        prop_group = [(i + self.offset) % k_upd for i, t in enumerate(trees) for _ in proposer_samples(t, cfg.credit)]
        solver, solver_group = [], []
        for r in results:
            rewards = [a.grade.reward for a in r.answers]
            n = len(rewards)
            mean = sum(rewards) / n
            sd = (sum((x - mean) ** 2 for x in rewards) / max(n - 1, 1)) ** 0.5
            for a, x in zip(r.answers, rewards):
                solver.append((r.prompt, a, (x - mean) / (sd + 1e-4) if sd > 0 else 0.0))
                solver_group.append(group[r.task.key])
        # Global per-group sample counts -> each update carries proposer_weight + solver_weight in total.
        mine_counts = [(prop_group.count(g), solver_group.count(g)) for g in range(k_upd)]
        count_parts = self.comm.all_gather(mine_counts)
        totals = [[sum(c[g][j] for c in count_parts) for j in (0, 1)] for g in range(k_upd)]
        updates = [[] for _ in range(k_upd)]
        for (a, adv), g in zip(prop, prop_group):
            updates[g].append(TrainSample(self.policy.encode(a.prompt), a.token_ids, adv,
                                          cfg.policy.proposer_weight / max(totals[g][0], 1),
                                          self.policy.allowed(a.choice) if a.choice else None, a.kind))
        for (p, a, adv), g in zip(solver, solver_group):
            updates[g].append(TrainSample(self.policy.encode(p), a.token_ids, adv,
                                          cfg.policy.solver_weight / max(totals[g][1], 1), None, 'answer'))
        timer.mark('prepare')
        # Subtimings are nested separately so timing.train is still counted exactly once.
        detail = {'optimizer_s': 0.0}
        learner = self.policy.learner
        if cfg.policy.sleep_between_phases and learner is not None:
            start = time.perf_counter()
            self.policy.backend.sleep()
            detail['sleep_s'] = round(time.perf_counter() - start, 4)
        train_stats, norms, roles = dict(tokens=0, samples=0, kl=0.0), [], []
        for batch in updates:                      # sequential optimizer steps on one generation batch
            st = learner.accumulate(batch)
            for k in train_stats:
                train_stats[k] += st[k]
            start = time.perf_counter()
            norms.append(learner.step(self.comm))
            detail['optimizer_s'] += time.perf_counter() - start
            rs = st.get('roles', {})
            for r, x in getattr(learner, 'last_role_norms', {}).items():   # global per-role norms when balancing
                rs.setdefault(r, {})['global_grad'] = x
            roles.append(rs)
        self._roles = roles
        if learner is not None:
            if cfg.policy.sleep_between_phases:
                self.policy.backend.wake()
                detail.update(getattr(self.policy.backend, 'wake_stats', {}))
            start = time.perf_counter()
            self.policy.sync()
            detail['sync_s'] = round(time.perf_counter() - start, 4)
        detail['optimizer_s'] = round(detail['optimizer_s'], 4)
        self._train_detail = detail
        timer.mark('train')
        self.questions += len(keys)
        record = self._record(trees, keys, copies, stats, values, results, prop, solver, train_stats, norms, timer)
        return record

    def _evaluate(self, trees, k_upd, seen, values, stats, stage=1) -> list:
        """Deduplicate this stage's problem leaves across ranks, solve the new keys, score them.
        Every rank sees the same ordered list of unique keys; keys already solved this round are reused."""
        cfg, comm = self.cfg, self.comm
        mine_leaves = [(leaf, (i + self.offset) % k_upd) for i, t in enumerate(trees) for leaf in t.leaves()
                       if leaf.kind == 'problem' and leaf.stage == stage]
        gathered = comm.all_gather([(leaf.task.key, leaf.task, g) for leaf, g in mine_leaves])
        new = []
        for part in gathered:
            for key, task, g in part:
                if key not in self._unique:
                    new.append(key)
                self._unique.setdefault(key, task)
                self._group.setdefault(key, g)
                self._copies[key] += 1
        new = [k for k in new if k not in seen]
        seen.update(new)
        mine = new[comm.rank::comm.world]
        results = solve([self._unique[k] for k in mine], self.env, self.policy, cfg.solve, self.max_tokens)
        local_values = {r.task.key: (score(r, cfg.value), r.stats) for r in results}
        for part in comm.all_gather(local_values):
            for k, (v, s) in part.items():
                values[k], stats[k] = v, s
        for k in new:
            stats[k]['stage'] = stage
        return results

    # --- records ---------------------------------------------------------------------
    def _record(self, trees, keys, copies, stats, values, results, prop, solver, train_stats, norms, timer):
        nodes = [n for t in trees for n in t.walk() if n.kind != 'root']
        local = dict(
            proposals=sum(n.kind in ('problem', 'invalid') for n in nodes),
            invalid=sum(n.kind == 'invalid' for n in nodes),
            ideas=sum(n.kind == 'idea' and bool(n.actions) for n in nodes),   # revision nodes generate nothing
            depth=max((n.depth for n in nodes), default=0),
            invalid_reasons=dict(Counter(n.reason.split(':')[0] for n in nodes if n.kind == 'invalid')),
            proposer_tokens=sum(len(a.token_ids) for n in nodes for a in n.actions),
            solver_tokens=sum(len(a.token_ids) for r in results for a in r.answers),
            probe_tokens=sum(len(a.token_ids) for r in results for v in r.probes.values() for a in v),
            proposer_samples=len(prop), solver_samples=len(solver),
            nonzero_proposer=sum(adv != 0 for _, adv in prop), nonzero_solver=sum(adv != 0 for *_, adv in solver),
            train_tokens=train_stats['tokens'], timing=timer.marks, train_detail=self._train_detail, roles=getattr(self, '_roles', []), norms=norms)
        parts = self.comm.all_gather(dict(local, trees=[t.to_json() for t in trees]))
        if not self.comm.is_main:
            return {}
        agg = defaultdict(int)
        for p in parts:
            for k, v in p.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    agg[k] = max(agg[k], v) if k == 'depth' else agg[k] + v
        reasons = Counter()
        for p in parts:
            reasons.update(p['invalid_reasons'])
        ps = [stats[k]['p'] for k in keys]
        record = dict(
            round=self.round, questions=self.questions, unique=len(keys), copies=sum(copies.values()),
            mixed=sum(0 < stats[k]['hits'] < stats[k]['n'] for k in keys),
            mean_p=sum(ps) / len(ps) if ps else None, mean_value=sum(values.values()) / len(values) if values else None,
            grad_norm=next((n for n in norms if not math.isfinite(n)), max(norms)), grad_norms=norms, invalid_reasons=dict(reasons), timing=[p['timing'] for p in parts],
            train_detail=[p['train_detail'] for p in parts], roles=[p['roles'] for p in parts],
            **{k: v for k, v in agg.items()},
            tasks=[dict(key=k[:300], copies=copies[k], value=values[k], **stats[k]) for k in keys],
            trees=[t for p in parts for t in p['trees']])
        if self.env.name == 'omega6':
            record['family_questions'] = dict(family_counts(self.key_counts))
            record['root_families'] = self.root_families
        if hasattr(self,"field_counts"):
            record["field_counts"]=self.field_counts
            assert sum(x["accepted"] for x in self.field_counts)==len(keys)
            record["actual_updates"]=sum(x>0 for x in norms)
        if record['solver_samples'] != 8 * len(keys) or self.questions > self.cfg.run.question_budget:
            raise RuntimeError('Invalid Direct G8 budget')
        if not all(map(math.isfinite,norms)):
            raise FloatingPointError('nonfinite gradient')
        path = self.out / 'rounds' / f'round-{self.round:06}.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(record, default=str))
        os.replace(tmp, path)
        return record

    # --- checkpoints -----------------------------------------------------------------
    def _ckpt_name(self, round_: int) -> str:
        return f'round-{round_:06}.pt'

    def save(self):
        """Commit the pointer only after writing the checkpoint."""
        import torch
        ck = self.out / 'ckpt'
        calls = self.comm.all_gather(getattr(self.policy.backend, 'calls', None))
        if self.comm.is_main:
            ck.mkdir(exist_ok=True)
            learner = self.policy.learner
            target = ck / self._ckpt_name(self.round)
            tmp = target.with_suffix('.tmp')
            state = dict(adapter=learner.adapter_state() if learner else None,
                            optimizer=learner.opt.state_dict() if learner else None, round=self.round,
                            questions=self.questions, key_counts=dict(self.key_counts), config=self.cfg.to_dict(),
                            role='main', backend_calls=calls, policy_version=self.policy.version,
                            eval_pending=(self.out / 'evaluated' / f'q{self.questions:06d}.pending').exists())
            if self.mirror:
                self.mirror.save(target.name, state)
                return
            torch.save(state, tmp)
            os.replace(tmp, target)
        self.comm.barrier()
        if self.comm.is_main:
            pointer = ck / 'LATEST.tmp'
            pointer.write_text(self._ckpt_name(self.round))
            os.replace(pointer, ck / 'LATEST')
        self.comm.barrier()
        if self.comm.is_main:
            mine = sorted(p for p in ck.glob('round-*.pt') if not p.stem.endswith('-strong'))
            for old in mine[:-self.cfg.run.keep_checkpoints]:
                old.unlink()

    def resume(self) -> bool:
        import torch
        pointer = self.out / 'ckpt' / 'LATEST'
        if self.mirror:
            path = self.mirror.resume_path()
            if path is None:
                return False
        else:
            if not pointer.exists():
                return False
            path = self.out / 'ckpt' / pointer.read_text().strip()
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['config']['env'] != self.cfg.to_dict()['env'] or state['config']['propose'] != self.cfg.to_dict()['propose']:
            raise ValueError('checkpoint environment/proposal config differs from the requested run')
        if self.policy.learner is not None:
            self.policy.learner.load_state(state['adapter'], state['optimizer'])
        self.round, self.questions = state['round'], state['questions']
        self.key_counts = Counter(state['key_counts'])
        if hasattr(self.policy.backend, 'calls'):
            calls = state.get('backend_calls')
            if calls is None and os.getenv('RSI_IMPORT_DIRECT_CALLS') == '1':
                from rsi.train.continuity import legacy_calls
                if not self.cfg.solve.probes[0].get('separate_rng') or not self.cfg.run.archive_evals:
                    raise ValueError('Cannot infer legacy call stream')
                calls = legacy_calls(self.out, self.round, self.questions, self.comm.world,
                                     self.cfg.run.eval_splits, self.cfg.run.eval_every_questions)
            if calls is not None:
                if len(calls) != self.comm.world or not isinstance(calls[self.comm.rank], int):
                    raise ValueError('Generation stream does not match the rank layout')
                count = calls[self.comm.rank]
                # A due checkpoint is committed before assess(). Count that evaluation
                # only if it finished and the loop will not rerun it on resume.
                folder = self.out / 'evaluated'
                stem = f'q{self.questions:06d}'
                if state.get('eval_pending') and not (folder / (stem + '.pending')).exists():
                    if not (folder / (stem + '.done')).exists():
                        raise ValueError('Missing evaluation completion marker')
                    count += len(self.cfg.run.eval_splits or self.env.holdout_splits)
                self.policy.backend.calls = count
                self.policy.version = state.get('policy_version', self.round + 1) - 1
                print(f'RSI_STREAM rank={self.comm.rank} round={self.round} calls={count}', flush=True)
        # Rounds written after the checkpoint are not part of this run's history any more.
        stale = [p for p in (self.out / 'rounds').glob('round-*.json') if int(p.stem.split('-')[1]) > self.round]
        if stale and self.comm.is_main:
            archive = self.out / 'interrupted' / str(time.time_ns())
            archive.mkdir(parents=True)
            for p in stale:
                p.rename(archive / p.name)
        self.policy.sync()
        return True
