"""OMEGA families. Free-form JSON proposals: gcd (quotient chains), det (matrix determinant mod 1000), rank (matrix
rank), factors (second-largest prime factor), linear2 (integer linear systems). Field-choice proposals (letters): polygon
(rotation colourings), linear (integer systems). Held-out rows come from OMEGA (test_in, test_out, and train for fixed GRPO only)."""
from __future__ import annotations

import itertools
import json
import math
import random
import re

from rsi.core.types import Grade, InvalidProposal, Root, Task
from rsi.envs.base import Env, decode_fields, field_root, integer, last_boxed_int, payload, register

BOX = r' Present the answer in LaTex format: \boxed{Your answer}'
HOLDOUT_FOLDERS = {'gcd': 'omega', 'polygon': 'geometry_polygon_color', 'linear': 'algebra_linear_equation',
                   'linear2': 'algebra_linear_equation', 'det': 'arithmetic_matrix_determinant',
                   'rank': 'arithmetic_matrix_rank', 'factors': 'arithmetic_list_prime_factors'}


@register('omega')
class Omega(Env):
    solver_max_tokens = 1024
    holdout_splits = ('test_in', 'test_out')

    def __init__(self, family=None, data_dir=None, **options):
        super().__init__(family or 'gcd', data_dir, **options)
        if self.family not in HOLDOUT_FOLDERS:
            raise ValueError(f'omega family {self.family}')
        if self.data_dir is not None:
            folder = HOLDOUT_FOLDERS[self.family]
            if self.data_dir.name in HOLDOUT_FOLDERS.values():
                self.data_dir = self.data_dir.with_name(folder)
            elif (self.data_dir / folder).is_dir():
                self.data_dir = self.data_dir / folder

    def root(self, rng: random.Random) -> Root:
        seed = rng.getrandbits(32)
        return getattr(self, f'_root_{self.family}')(random.Random(seed), seed)

    def compile(self, root: Root, text: str) -> Task:
        return getattr(self, f'_compile_{self.family}')(root, text)

    def solver_prompt(self, task: Task):
        return [dict(role='user', content=task.question)]

    def grade(self, task: Task, response: str) -> Grade:
        value = last_boxed_int(response)
        ok = value is not None and value == int(task.gold)
        return Grade(reward=float(ok), correct=ok, answer_key=value)

    def holdout_task(self, row):
        return Task(question=row['question'], gold=int(row['gold']), key=row['id'], meta=dict(id=row['id']))

    # --- gcd: the proposer writes a common factor and a Euclidean quotient chain -------
    def _root_gcd(self, rng, seed):
        return Root(instruction=(
            'Create a greatest common factor problem. Output only JSON [positive_common_factor, '
            'list_of_positive_Euclidean_quotients]. The final quotient must be at least 2. You choose '
            'the depth and the quotient sizes. Both compiled operands must fit within ten billion.'), seed=seed)

    def _compile_gcd(self, root, text):
        try:
            # The payload is numbers only, so line comments ("# first quotient") carry no content: drop them.
            factor, chain = payload(re.sub(r'(#|//)[^\n]*', '', text))
        except (TypeError, ValueError):
            raise InvalidProposal('gcd payload shape') from None
        integer(factor, 1, 10**10)
        if type(chain) is not list or not 1 <= len(chain) <= 15:
            raise InvalidProposal('quotient chain length')
        integer(chain[-1], 2, 10**9)
        u, v = 1, 0
        for q in reversed(chain):
            u, v = integer(q, 1, 10**9) * u + v, u
        x, y = factor * u, factor * v
        if x > 10**10:
            raise InvalidProposal('operands exceed bound')
        question = f'What is the greatest common factor of {x} and {y}?' + BOX
        return Task(question, None if getattr(self,'unlabeled_training',False) else math.gcd(x, y), key=f'gcd:{min(x, y)}:{max(x, y)}', meta=dict(chain_len=len(chain)))

    # --- polygon: colour vertices and pick a rotation question ---------------------------
    def _root_polygon(self, rng, seed):
        mode = rng.choice(['fixed', 'max', 'count'])
        n = rng.randint(4, 14)
        fields = []
        for i in range(n):
            options = list('RBBR' if mode != 'count' or i >= 8 else 'RRB?')
            rng.shuffle(options)
            fields.append((f'clockwise vertex {i}', options))
        if mode == 'fixed':
            fields.append(('clockwise shift', rng.sample(range(n), 4)))
        return field_root(f'Design a polygon coloring for the {mode} rotation exercise. Include red and blue.',
                          fields, seed, mode=mode, n=n)

    def _compile_polygon(self, root, text):
        values = decode_fields(root, text)
        mode, n = root.meta['mode'], root.meta['n']
        pattern, shift = ''.join(values[:n]), (values[-1] if mode == 'fixed' else 0)
        return self.score_pattern(mode,n,pattern,shift)

    def score_pattern(self,mode,n,pattern,shift,reverse=False):
        if not {'R', 'B'} <= set(pattern):
            raise InvalidProposal('needs red and blue')
        if pattern.count('?') > 8:
            raise InvalidProposal('too many unknowns')

        def overlap(p, k):
            return sum(c == 'R' and p[(i + k) % n] == 'B' for i, c in enumerate(p))
        blind=getattr(self,'unlabeled_training',False)
        visible=pattern
        if reverse:pattern=pattern.translate(str.maketrans("RB","BR"))
        if mode == 'fixed':
            ask = f'After a clockwise rotation by {shift} positions, how many red vertices land on originally blue vertices?'
            ans = None if blind else overlap(pattern, shift)
        elif mode == 'max':
            ask = 'Over all clockwise rotations, what is the maximum number of red vertices that land on originally blue vertices?'
            ans = None if blind else max(overlap(pattern, k) for k in range(n))
        else:
            ask = ('How many completions of the uncolored vertices with red or blue admit a rotation sending all '
                   'red vertices to originally blue positions in the completed coloring?')
            ans = None if blind else 0
            for colors in (() if blind else itertools.product('RB', repeat=pattern.count('?'))):
                it = iter(colors)
                p = ''.join(next(it) if c == '?' else c for c in pattern)
                ans += any(overlap(p, k) == p.count('R') for k in range(n))
        if reverse:
            ask=re.sub(r'\b(red|blue)\b',lambda m:{'red':'blue','blue':'red'}[m[1]],ask)
        pattern=visible
        cells = ', '.join({'R': 'red', 'B': 'blue', '?': 'uncolored'}[c] for c in pattern)
        question = f'The vertices of a regular {n}-gon, starting at vertex 0 in clockwise order, are colored {cells}. {ask}' + BOX
        return Task(question, ans, key=f'polygon:{mode}:{pattern}:{shift}'+(':reverse' if reverse else ''))

    # --- linear: choose coefficients and a hidden integer solution -----------------------
    def _root_linear(self, rng, seed):
        n = rng.choice((2, 3, 4))
        var = 'xyzw'[:n]
        fields = [(f'coefficient of {v} in equation {i + 1}', rng.sample(range(-12, 13), 4)) for i in range(n) for v in var]
        fields += [(f'hidden solution value of {v}', rng.sample(range(-50, 51), 4)) for v in var]
        return field_root(f'Design an invertible {n}-variable system. A student will see the resulting equations and solve for x.',
                          fields, seed, n=n)

    def _compile_linear(self, root, text):
        import sympy
        values, n = decode_fields(root, text), root.meta['n']
        matrix = [values[i * n:(i + 1) * n] for i in range(n)]
        solution = values[n * n:]
        A = sympy.Matrix(matrix)
        if not A.det():
            raise InvalidProposal('singular system')
        b = A * sympy.Matrix(solution)
        var = 'xyzw'[:n]
        equations = [' + '.join(f'({c})*{v}' for c, v in zip(row, var)) + f' = {rhs}' for row, rhs in zip(matrix, b)]
        question = 'Solve ' + ', '.join(equations) + ' for x.' + BOX
        return Task(question, int(solution[0]), key='linear:' + re.sub(r'\s+', '', question))


    # --- free-form JSON families (added 2026-12-08) -------------------------------------
    def _root_det(self, rng, seed):
        return Root(instruction=(
            'Create a matrix determinant problem. Output only JSON: a square matrix of integers as a list of rows. '
            'You choose the size (2x2 up to 6x6) and the entries (each between -20 and 20). The student will be '
            'asked for the determinant modulo 1000.'), seed=seed)

    def _compile_det(self, root, text):
        import sympy
        m = _matrix(text, 2, 6, 200, square=True)
        ans = None if getattr(self,'unlabeled_training',False) else int(sympy.Matrix(m).det()) % 1000
        question = ('Find the determinant of the following matrix. Round to the nearest integer, then give your '
                    'answer modulo 1000:\n' + _show(m)) + '\n\n' + BOX.strip()
        return Task(question, ans, key='det:' + json.dumps(m, separators=(',', ':')), meta=dict(size=len(m)))

    def _root_rank(self, rng, seed):
        return Root(instruction=(
            'Create a matrix rank problem. Output only JSON: a matrix of integers as a list of rows. You choose the '
            'shape (2 to 6 rows and 2 to 6 columns) and the entries (each between -100 and 100); you may build rows '
            'as combinations of other rows. The student will be asked for the rank.'), seed=seed)

    def _compile_rank(self, root, text):
        import sympy
        m = _matrix(text, 2, 6, 1000)
        question = 'Find the rank of the matrix:\n' + _show(m) + '\n\n' + BOX.strip()
        return Task(question, None if getattr(self,'unlabeled_training',False) else int(sympy.Matrix(m).rank()), key='rank:' + json.dumps(m, separators=(',', ':')),
                    meta=dict(rows=len(m), cols=len(m[0])))

    def _root_factors(self, rng, seed):
        return Root(instruction=(
            'Create a prime factor problem. Output only JSON: a list of 2 to 10 primes, repeats allowed, with at least '
            'two different primes. Their product N must be at most one billion. The student will be asked for the '
            'second-largest prime factor of N.'), seed=seed)

    def _compile_factors(self, root, text):
        import sympy
        ps = payload(text)
        if type(ps) is not list or not 2 <= len(ps) <= 10:
            raise InvalidProposal('prime list length')
        n = 1
        for q in ps:
            integer(q, 2, 10**6)
            if not sympy.isprime(q):
                raise InvalidProposal('not prime')
            n *= q
        if n > 10**12:
            raise InvalidProposal('product exceeds bound')
        if not getattr(self,'unlabeled_training',False) and set(sympy.factorint(n))!=set(ps):raise InvalidProposal('factor verification')
        distinct = sorted(set(ps))
        if len(distinct) < 2:
            raise InvalidProposal('needs two different primes')
        question = f'What is the second-largest prime factor of {n}?\n\n' + BOX.strip()
        return Task(question, None if getattr(self,'unlabeled_training',False) else distinct[-2], key=f'factors:{n}', meta=dict(primes=len(ps)))

    def _root_linear2(self, rng, seed):
        return Root(instruction=(
            'Create a system of linear equations with a unique integer solution. Output only JSON of the form '
            '{"coefficients": [[2, 1], [1, -1]], "solution": [3, -4]}: coefficients is an n x n list of integer rows '
            '(n from 2 to 4, entries between -30 and 30, invertible) and solution lists the n integer values (each '
            'between -50 and 50) of the variables. The student sees the equations and solves for the first variable.'),
            seed=seed)

    def _compile_linear2(self, root, text):
        import sympy
        data = payload(text)
        if isinstance(data, dict):
            data = [data.get('coefficients'), data.get('solution')]
        try:
            rows, sol = data
        except (TypeError, ValueError):
            raise InvalidProposal('linear payload shape') from None
        m = _matrix(json.dumps(rows), 2, 4, 30, square=True)
        if type(sol) is not list or len(sol) != len(m):
            raise InvalidProposal('solution length')
        sol = [integer(v, -50, 50) for v in sol]
        if not sympy.Matrix(m).det():
            raise InvalidProposal('singular system')
        names = _letters(m, len(m))
        eqs = []
        for row in m:
            rhs = sum(c * v for c, v in zip(row, sol))
            lhs = ' + '.join(f'{c}*{x}' for c, x in zip(row, names)).replace('+ -', '- ')
            eqs.append(f'{lhs} = {rhs}')
        question = 'Solve ' + ', '.join(eqs) + f' for {names[0]}.\n\n' + BOX.strip()
        return Task(question, None if getattr(self,'unlabeled_training',False) else sol[0], key='linear2:' + json.dumps([m, sol], separators=(',', ':')), meta=dict(n=len(m)))


def _matrix(text, lo, hi, bound, square=False):
    m = payload(text) if isinstance(text, str) else text
    if type(m) is not list or not lo <= len(m) <= hi or any(type(r) is not list for r in m):
        raise InvalidProposal('matrix shape')
    width = len(m[0])
    if not lo <= width <= hi or any(len(r) != width for r in m) or (square and width != len(m)):
        raise InvalidProposal('matrix shape')
    for r in m:
        for x in r:
            integer(x, -bound, bound)
    return m


def _show(m):
    return '[' + ',\n '.join('[' + ', '.join(map(str, r)) + ']' for r in m) + ']'


def _letters(m, n):
    """Variable names that vary with the system (as OMEGA's do) but are fixed for a given proposal."""
    import zlib
    pool = 'abcdfghjklmnpqrstuvwxyz'
    h = zlib.crc32(json.dumps(m).encode())
    out = []
    while len(out) < n:
        c = pool[h % len(pool)]
        h //= len(pool)
        if c not in out:
            out.append(c)
        h = h or zlib.crc32(''.join(out).encode())
    return out


@register('omega6')
class Omega6(Omega):
    """Six generators and one shared integer Solver. Family IDs are metadata only."""
    families = ('gcd', 'factors', 'det', 'rank', 'linear2', 'polygon')
    solver_max_tokens = 2048

    def __init__(self, family=None, data_dir=None, **options):
        Env.__init__(self, family, data_dir, **options)
        self.parts = {f: Omega(f, data_dir) for f in self.families}

    def family_root(self, family, rng):
        root = self.parts[family].root(rng)
        root.meta['family'] = family
        return root

    def root(self, rng):
        return self.family_root(rng.choice(self.families), rng)

    def compile(self, root, text):
        family = root.meta['family']
        task = self.parts[family].compile(root, text)
        task.meta['family'] = family
        if not task.key.startswith(family + ':'):
            raise RuntimeError('unexpected family key')
        return task

    def holdout(self, split):
        tasks = []
        for family, env in self.parts.items():
            for task in env.holdout(split):
                task.key = family + ':' + task.key
                task.meta['family'] = family
                tasks.append(task)
        return tasks
