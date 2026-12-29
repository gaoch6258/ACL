"""Greedy held-out evaluation, split across ranks; per-item results are kept for audits."""
from __future__ import annotations

import json
import os
from pathlib import Path

from rsi.policy.policy import Gen


def evaluate(env, policy, comm, splits, max_tokens, out: Path, round_: int, questions: int, limit: int = 0, archive=False) -> dict:
    archive = archive or env.name == "knights"
    results = {}
    for split in splits:
        tasks = env.holdout(split)
        tasks = tasks[:limit] if limit else tasks          # probes: a fixed prefix subset
        mine = list(range(comm.rank, len(tasks), comm.world))
        gens = [Gen(policy.render(env.solver_prompt(tasks[i])), 1, max_tokens, greedy=True) for i in mine]
        outs = policy.generate(gens)
        local = [(tasks[i].key, bool(env.grade(tasks[i], o[0][1]).correct), bool(o[0][2])) for i, o in zip(mine, outs)]
        if archive:
            chunks = comm.all_gather([(i, item, o[0][1]) for i, item, o in zip(mine,local,outs,strict=True)])
            ordered = sorted(row for part in chunks for row in part)
        if archive and comm.is_main:
            import gzip
            if [r[0] for r in ordered] != list(range(len(tasks))):
                raise ValueError('full answer archive requires one complete local evaluation')
            folder = out / 'eval'
            folder.mkdir(exist_ok=True)
            dest = folder / f'{round_:06}-{split}.answers.jsonl.gz'
            tmp = dest.with_suffix('.tmp')
            with gzip.open(tmp, 'wt', compresslevel=1) as f:
                for _, (key, correct, truncated), answer in ordered:
                    f.write(json.dumps(dict(id=key, correct=correct, truncated=truncated, output=answer)) + '\n')
            os.replace(tmp, dest)
        items = sorted(x for part in comm.all_gather(local) for x in part)
        results[split] = dict(correct=sum(c for _, c, _ in items), total=len(items),
                              truncated=sum(t for *_, t in items))
        if env.name == 'omega6':
            for family in env.families:
                part = [i for i in items if i[0].startswith(family+':')]
                results[family+'_'+split] = dict(correct=sum(int(i[1]) for i in part), total=len(part),
                                                 truncated=sum(int(i[2]) for i in part))
        if comm.is_main:
            d = out / 'eval'
            d.mkdir(exist_ok=True)
            (d / f'{round_:06}-{split}.json').write_text(json.dumps(items))
    if comm.is_main:
        with open(out / 'evals.jsonl', 'a') as f:
            for split, r in results.items():
                f.write(json.dumps(dict(round=round_, questions=questions, split=split, **r)) + '\n')
    return results
