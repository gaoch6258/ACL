"""CRUX output prediction with a fixed grammar."""
from __future__ import annotations

import ast
import builtins
import json
import random
import re
from rsi.core.types import Grade, InvalidProposal, Root, Task
from rsi.envs.base import Env, decode_fields, field_root, last_tag, payload, register

HEADER = 'Predict the exact return value of this Python call. Return only the Python literal in <answer>...</answer>.\n'
TRACE = 'Trace the function step by step, then give the exact Python literal in <answer>...</answer>.'

# --- operation library: (input type, output type, expression, needs) ------------------------
# Types: L list[int], S str, W list[str], D dict[str,int], I int. {x} is the running value,
# k an int parameter and s a str parameter.
OPS = [
    ('L', 'L', 'sorted({x})', ''), ('L', 'L', '{x}[::-1]', ''), ('L', 'L', '[v * k for v in {x}]', 'k'),
    ('L', 'L', '[v for v in {x} if v % 2 == 0]', ''), ('L', 'L', '[v + i for i, v in enumerate({x})]', ''),
    ('L', 'L', '{x}[1:] + {x}[:1]', ''), ('L', 'L', 'sorted(set({x}))', ''), ('L', 'L', '[abs(v - k) for v in {x}]', 'k'),
    ('L', 'L', '[v // 2 if v % 2 == 0 else 3 * v + 1 for v in {x}]', ''), ('L', 'L', '{x}[::2]', ''),
    ('L', 'L', '[{x}[i] - {x}[i - 1] for i in range(1, len({x}))]', ''), ('L', 'L', '[sum({x}[:i + 1]) for i in range(len({x}))]', ''),
    ('L', 'L', '[v for v in {x} if v > k]', 'k'), ('L', 'L', '{x} + [len({x})]', ''),
    ('L', 'L', '[max({x}[:i + 1]) for i in range(len({x}))]', ''), ('L', 'L', 'sorted({x}, key=lambda v: (v % 3, v))', ''),
    ('L', 'L', '[v % k if k else v for v in {x}]', 'k'), ('L', 'L', '{x}[k:] + {x}[:k]', 'k'),
    ('L', 'I', 'sum({x})', ''), ('L', 'I', 'len({x})', ''), ('L', 'I', 'max({x})', ''), ('L', 'I', '{x}.count(k)', 'k'),
    ('L', 'I', 'sum(v for v in {x} if v % 2)', ''), ('L', 'I', '{x}.index(min({x}))', ''), ('L', 'I', 'len(set({x}))', ''),
    ('L', 'D', '{{str(v): {x}.count(v) for v in {x}}}', ''), ('L', 'D', '{{str(i): v for i, v in enumerate({x})}}', ''),
    ('L', 'S', "'-'.join(str(v) for v in {x})", ''), ('L', 'S', "''.join(chr(97 + v % 26) for v in {x})", ''),
    ('S', 'S', '{x}.upper()', ''), ('S', 'S', '{x}[::-1]', ''), ('S', 'S', "{x}.replace(s, '')", 's'), ('S', 'S', '{x}.swapcase()', ''),
    ('S', 'S', "''.join(sorted({x}))", ''), ('S', 'S', '{x}.title()', ''), ('S', 'S', "''.join(c for c in {x} if c.isalpha())", ''),
    ('S', 'S', "{x}.center(len({x}) + 4, '*')", ''), ('S', 'S', '{x}.zfill(10)', ''), ('S', 'S', "''.join(c * 2 for c in {x})", ''),
    ('S', 'S', '{x}.capitalize()', ''), ('S', 'S', '{x}[1:] + {x}[:1]', ''), ('S', 'S', '{x}.strip(s)', 's'),
    ('S', 'S', "{x}.replace(s, s.upper())", 's'), ('S', 'S', '{x}[::2]', ''), ('S', 'S', "s.join({x}.split())", 's'),
    ('S', 'W', '{x}.split()', ''), ('S', 'W', '{x}.split(s)', 's'), ('S', 'W', 'list({x})', ''),
    ('S', 'W', '[w for w in {x}.split() if len(w) > 2]', ''), ('S', 'W', 'list({x}.partition(s))', 's'),
    ('S', 'I', 'len({x})', ''), ('S', 'I', '{x}.count(s)', 's'), ('S', 'I', '{x}.find(s)', 's'),
    ('S', 'I', 'sum(c.isdigit() for c in {x})', ''), ('S', 'I', '{x}.rfind(s)', 's'), ('S', 'I', 'len(set({x}))', ''),
    ('W', 'W', 'sorted({x})', ''), ('W', 'W', '[w.upper() for w in {x}]', ''), ('W', 'W', '[w[::-1] for w in {x}]', ''),
    ('W', 'W', '[w for w in {x} if s in w]', 's'), ('W', 'W', 'sorted({x}, key=len)', ''), ('W', 'W', '{x}[::-1]', ''),
    ('W', 'W', '[w + s for w in {x}]', 's'), ('W', 'W', 'list(dict.fromkeys({x}))', ''), ('W', 'W', '[w[:2] for w in {x}]', ''),
    ('W', 'S', "' '.join({x})", ''), ('W', 'S', 's.join({x})', 's'), ('W', 'S', "''.join(w[0] for w in {x} if w)", ''),
    ('W', 'S', "','.join(sorted({x}))", ''),
    ('W', 'D', '{{w: len(w) for w in {x}}}', ''), ('W', 'D', '{{w: {x}.count(w) for w in {x}}}', ''),
    ('W', 'D', '{{w[0]: i for i, w in enumerate({x}) if w}}', ''),
    ('W', 'I', 'len({x})', ''), ('W', 'I', 'sum(len(w) for w in {x})', ''), ('W', 'I', 'len(set({x}))', ''),
    ('D', 'D', 'dict(sorted({x}.items()))', ''), ('D', 'D', '{{key: v * 2 for key, v in {x}.items()}}', ''),
    ('D', 'D', '{{key: v for key, v in {x}.items() if v > 1}}', ''), ('D', 'D', '{{**{x}, s: len({x})}}', 's'),
    ('D', 'D', '{{key.upper(): v for key, v in {x}.items()}}', ''),
    ('D', 'L', 'sorted({x}.values())', ''), ('D', 'L', 'list({x}.values())', ''), ('D', 'L', '[v for key, v in sorted({x}.items())]', ''),
    ('D', 'W', 'sorted({x})', ''), ('D', 'W', 'list({x})', ''), ('D', 'W', '[key for key, v in {x}.items() if v % 2 == 0]', ''),
    ('D', 'I', 'sum({x}.values())', ''), ('D', 'I', 'len({x})', ''), ('D', 'I', 'max({x}.values(), default=0)', ''),
    ('I', 'I', '{x} * k', 'k'), ('I', 'I', '{x} % 7', ''), ('I', 'I', '{x} // 2', ''), ('I', 'I', '{x} * {x} - k', 'k'),
    ('I', 'S', 'str({x})', ''), ('I', 'S', 'bin({x})', ''), ('I', 'L', 'list(range({x} % 6))', ''), ('I', 'L', '[{x}] * 3', ''),
]
WORDS = ['apple', 'banana', 'kiwi', 'data', 'science', 'hello', 'world', 'abc', 'racecar', 'python', 'a1b2', 'Zeta',
         'moon', 'sun', 'AbBa', 'x', '', 'level', 'tree', 'node', 'cloud7computing', 'Test', 'aaa', 'b']
PARAM = {'L': 'values', 'S': 'text', 'W': 'words', 'D': 'table'}
SAFE_BUILTINS = {k: getattr(builtins, k) for k in (
    'abs all any bool chr dict divmod enumerate filter float format frozenset int isinstance len list map max min '
    'ord pow range repr reversed round set slice sorted str sum tuple zip bin hex oct').split()}


def literal(kind: str, rng: random.Random):
    if kind == 'L':
        return [rng.randint(-9, 20) for _ in range(rng.randint(0, 8))]
    if kind == 'S':
        return ' '.join(rng.choice(WORDS) for _ in range(rng.randint(1, 4))) if rng.random() < .6 else \
            ''.join(rng.choice('abcxyzAB12 -') for _ in range(rng.randint(0, 12)))
    if kind == 'W':
        return [rng.choice(WORDS) for _ in range(rng.randint(0, 6))]
    if kind == 'D':
        return {rng.choice(WORDS) or 'k': rng.randint(-3, 9) for _ in range(rng.randint(0, 5))}
    if kind == 'k':
        return rng.randint(-3, 9)
    if kind == 's':
        return rng.choice(['a', 'an', 'o', '-', ' ', 'ab', 'e', 'x', '1', ','])
    raise ValueError(kind)


def typed_literal(value):
    """Python equality conflates True with 1 and lists with tuples; compare types recursively."""
    if type(value) is dict:
        return (dict, frozenset((typed_literal(k), typed_literal(v)) for k, v in value.items()))
    if type(value) in (set, frozenset):
        return (type(value), frozenset(map(typed_literal, value)))
    if type(value) in (list, tuple):
        return (type(value), tuple(map(typed_literal, value)))
    return (type(value), value)


def extract_literal(text: str):
    s = last_tag(text)
    s = (s if s is not None else text).strip()
    if s.startswith('```'):
        s = s.strip('`')
        s = s[len('python'):] if s.startswith('python') else s
        s = s.strip()
    elif len(s) > 1 and s[0] == s[-1] == '`':
        s = s[1:-1].strip()
    return ast.literal_eval(s)


@register('crux')
class Crux(Env):
    solver_max_tokens = 512

    def __init__(self, family=None, data_dir=None, **options):
        super().__init__(family or 'grammar', data_dir, **options)
        self.min_steps = options.get('min_steps', 2)
        self.max_steps = options.get('max_steps', 4)
        if self.family != 'grammar': raise ValueError('CRUX requires grammar mode')

    def root(self, rng):
        seed = rng.getrandbits(32)
        return self._root_grammar(random.Random(seed),seed)

    def compile(self, root, text):
        if self.family == 'grammar':
            return self._compile_grammar(root, text)

    def _root_grammar(self, rng, seed):
        primary = rng.choice('LSWD')
        extra = rng.choice(['', 'k', 's'])
        steps, kind, fields, templates = rng.randint(self.min_steps, self.max_steps), primary, [], []
        for i in range(steps):
            usable = [op for op in OPS if op[0] == kind and (not op[3] or op[3] == extra)]
            out = rng.choice(sorted({op[1] for op in usable}))
            pool = [op for op in usable if op[1] == out]
            while len(pool) < 4:
                pool = pool + pool
            options = rng.sample(pool, 4)
            templates.append([op[2] for op in options])
            fields.append((f'step {i + 1}', [op[2].format(x='x') for op in options]))
            kind = out
        fields.append((f'argument {PARAM[primary]}', [repr(literal(primary, rng)) for _ in range(4)]))
        if extra:
            fields.append((f'argument {extra}', [repr(literal(extra, rng)) for _ in range(4)]))
        return field_root('Build a Python function and a call whose return value a student must predict. '
                          'Each step transforms the running value x. Choose steps and arguments so that '
                          'predicting the result is challenging but possible.', fields, seed,
                          primary=primary, extra=extra, steps=steps, templates=templates)

    def grammar_code(self, root, values):
        steps, primary, extra = root.meta['steps'], root.meta['primary'], root.meta['extra']
        names = 'abcdefgh'
        params = [PARAM[primary]] + ([extra] if extra else [])
        lines, prev = [], PARAM[primary]
        for i, (expr, options) in enumerate(zip(values[:steps], root.meta['templates'])):
            expr = options[root.meta['fields'][i].index(expr)]
            lines.append(f'    {names[i]} = {expr.format(x=prev)}')
            prev = names[i]
        lines.append(f'    return {prev}')
        code = f'def f({", ".join(params)}):\n' + '\n'.join(lines)
        return code

    def _compile_grammar(self, root, text):
        values = decode_fields(root, text)
        steps = root.meta['steps']
        code = self.grammar_code(root, values)
        args = values[steps:]
        call = f'f({", ".join(args)})'
        gold = self._execute(code, [ast.literal_eval(a) for a in args])
        return Task(HEADER + code + '\nCall: ' + call, gold, key=code + '\n' + call, meta=dict(steps=steps))

    def _execute(self, code, args, name='f') -> str:
        ns = {'__builtins__': SAFE_BUILTINS}
        try:
            exec(compile(code, 'proposal', 'exec'), ns)
            result = repr(ns[name](*args))
        except Exception as e:  # runtime errors make the proposal invalid, as in CRUX
            raise InvalidProposal(f'runtime {type(e).__name__}') from None
        if len(result) > 400:
            raise InvalidProposal('oversize output')
        return result

    # --- solving -----------------------------------------------------------------------
    def solver_prompt(self, task):
        return [dict(role='user', content=task.question.replace(
            'Return only the Python literal in <answer>...</answer>.', TRACE))]

    def direct_question(self, task):
        return task.question + '\nAnswer immediately with only the literal in <answer>...</answer>, no explanation.'

    def grade(self, task, response):
        try:
            value = typed_literal(extract_literal(response))
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return Grade(0.0, False, None)
        ok = value == typed_literal(ast.literal_eval(task.gold))
        return Grade(float(ok), ok, value)

    def holdout_task(self, row):
        return Task(row['question'], json.loads(row['gold']) if row['gold'].startswith('"') else row['gold'],
                    key=row['id'], meta=dict(id=row['id']))
