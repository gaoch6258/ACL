"""Knights and Knaves: the proposer picks one statement per speaker from four sampled options."""
from __future__ import annotations

import contextlib
import io
import json
import random

from rsi.core.types import Grade, InvalidProposal, Task
from rsi.envs.base import Env, decode_fields, field_root, register
from rsi.envs._vendor import kk_score, lib_kk

HEADER = ('<|im_start|>system\nYou are a helpful assistant. The assistant first thinks about the reasoning process in the '
          'mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> '
          '</think> and<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer '
          'here </answer>.  Now the user asks you to solve a logical reasoning problem. After thinking, when you finally '
          'reach a conclusion, clearly state the identity of each character within <answer> </answer> tags. i.e., <answer> '
          '(1) Zoey is a knight\n(2) ... </answer>.\n<|im_end|>\n')


@register('knights')
class Knights(Env):
    solver_max_tokens = 2048

    def root(self, rng):
        seed = rng.getrandbits(32)
        n = random.Random(seed).randint(3, 7)
        sampler = lib_kk.KKProblemSampler(seed, n)
        menus = list(zip(*(sampler.sample() for _ in range(4))))
        root = field_root('Choose one logical statement for each speaker (indices start at 0). Make a unique-solution '
                          'Knights and Knaves puzzle that a student can sometimes solve.',
                          [(f'speaker {i}', [repr(s) for s in opts]) for i, opts in enumerate(menus)], seed, n=n)
        root.meta['statements'] = [list(opts) for opts in menus]
        return root

    def compile(self, root, text):
        decode_fields(root, text)  # validates length and letters
        menus = root.meta['statements']
        stmts = tuple(opts['ABCD'.index(c)] for opts, c in zip(menus, text.strip()))
        stmts = tuple(_immutable(s) for s in stmts)
        hits = lib_kk.find_solution(stmts)
        if len(hits) != 1:
            raise InvalidProposal('not a unique solution')
        fmt = lib_kk.KKProblemFormatter(root.seed, dict(statements=stmts, solution=hits[0])).format_problem()
        gold = '\n'.join(f"({i + 1}) {name} is a {'knight' if bit else 'knave'}"
                         for i, (name, bit) in enumerate(zip(fmt['names'], hits[0])))
        question = fmt['quiz']
        return Task(question, gold, key=str(stmts), meta=dict(n=root.meta['n']))

    def solver_prompt(self, task):
        return HEADER + '<|im_start|>user\n' + task.question + '\n<|im_end|>\n<|im_start|>assistant\n<think>'

    def probe_prompt(self, task, probe):
        if probe != 'direct':
            raise ValueError(probe)
        return (HEADER + '<|im_start|>user\n' + task.question + '\n<|im_end|>\n<|im_start|>assistant\n<think> </think>\n<answer>')

    def grade_probe(self, task, response, probe):
        return self.grade(task, response, prefix='<think> </think>\n<answer>')

    def grade(self, task, response, prefix='<think>'):
        with contextlib.redirect_stdout(io.StringIO()):
            score = kk_score.compute_score('Assistant: ' + prefix + response, {'solution_text_format': task.gold})
            names = list(kk_score.parse_solution_text_format(task.gold))
            answer, _ = kk_score.extract_solution('Assistant: ' + prefix + response)
            parsed = kk_score.parse_model_answer(answer, names) if answer else None
        key = tuple(sorted(parsed.items())) if parsed else None
        return Grade(float(score), score == 3, key)

    def holdout(self, split):
        rows = [json.loads(l) for l in (self.data_dir / f'{split}.jsonl').read_text().splitlines()]
        out = []
        for r in rows:
            q = r['question'].split('<|im_start|>user\n', 1)[1].rsplit('\n<|im_end|>', 1)[0]
            out.append(Task(q, json.loads(r['gold']), key=r['id'], meta=dict(id=r['id'])))
        return out


def _immutable(x):
    if isinstance(x, list):
        return tuple(_immutable(v) for v in x)
    return x
