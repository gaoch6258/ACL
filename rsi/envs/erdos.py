"""Erdős graph questions: triangles through a node, connected components, diameter."""
from __future__ import annotations

import itertools
import random
import re

from rsi.core.types import Grade, InvalidProposal, Root, Task
from rsi.envs.base import Env, decode_fields, field_root, last_tag, payload, register

KINDS = ('triangles', 'connected_component_number', 'diameter')


@register('erdos')
class Erdos(Env):
    """family 'fields' (default): pick up to four edge toggles and the query node from offered options.
    family 'json': the legacy free-form JSON proposal."""
    solver_max_tokens = 512

    def __init__(self, family=None, data_dir=None, **options):
        super().__init__(family or 'fields', data_dir, **options)

    def root(self, rng):
        seed = rng.getrandbits(32)
        r = random.Random(seed)
        n = r.randint(6, 22)
        kind = r.choice(KINDS)
        density = r.uniform(.06, .42)
        edges = {(a, b) for a, b in itertools.combinations(range(n), 2) if r.random() < density}
        if kind == 'diameter':
            edges.update((r.randrange(i), i) for i in range(1, n))
        edges = sorted(edges)
        target = r.randrange(n)
        meta = dict(kind=kind, n=n, edges=[list(e) for e in edges], target=target)
        if self.family == 'fields':
            # 13 distinct pairs across the four slots, so no toggle can repeat
            pairs = iter([list(p) for p in r.sample(list(itertools.combinations(range(n), 2)), 13)])
            fields = [('toggle 1', [next(pairs) for _ in range(4)])]
            fields += [(f'toggle {s}', [next(pairs) for _ in range(3)] + ['none']) for s in (2, 3, 4)]
            if kind == 'triangles':
                fields.append(('query node', r.sample(range(n), 4)))
            root = field_root(f'Design a new {kind} exercise by toggling edges of this undirected graph (adding an absent '
                              f'edge or removing a present one). Node range 0..{n - 1}. Edges {edges}', fields, seed, **meta)
            return root
        return Root(instruction=(
            f'Design a new {kind} exercise on this undirected graph. Choose one to four edges to toggle. '
            'Return only a JSON object. The "toggle" field is an array of distinct undirected edges, each a pair '
            'of different integer node IDs. The "node" field is an integer node ID. '
            f'Node range 0..{n - 1}. Edges {edges}'), seed=seed,
            meta=meta)

    def compile(self, root, text):
        import networkx as nx
        if self.family == 'fields':
            values = decode_fields(root, text)
            toggles = [v for v in values[:4] if v != 'none']
            obj = dict(toggle=toggles, node=values[4] if root.meta['kind'] == 'triangles' else root.meta['target'])
        else:
            obj = payload(text)
        if not isinstance(obj, dict) or not isinstance(obj.get('toggle'), list):
            raise InvalidProposal('toggle field')
        n, kind = root.meta['n'], root.meta['kind']
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(map(tuple, root.meta['edges']))
        edits = obj['toggle']
        if not 1 <= len(edits) <= 4:
            raise InvalidProposal('edit count')
        seen = set()
        for e in edits:
            if not (isinstance(e, list) and len(e) == 2 and all(type(v) is int and 0 <= v < n for v in e) and e[0] != e[1]):
                raise InvalidProposal('invalid edge')
            u, v = sorted(e)
            if (u, v) in seen:
                raise InvalidProposal('repeated edge')
            seen.add((u, v))
            (g.remove_edge if g.has_edge(u, v) else g.add_edge)(u, v)
        edges = sorted(tuple(sorted(e)) for e in g.edges)
        desc = f'Undirected graph with all nodes 0 through {n - 1}. Edges: {edges}. '
        if kind == 'triangles':
            t = obj.get('node', root.meta['target'])
            if type(t) is not int or t not in g:
                raise InvalidProposal('query node')
            q, gold = f'How many triangles include node {t}?', nx.triangles(g, t)
        elif kind == 'diameter':
            if not nx.is_connected(g):
                raise InvalidProposal('disconnected diameter')
            q, gold = 'What is the diameter?', nx.diameter(g)
        else:
            q, gold = 'How many connected components are there?', nx.number_connected_components(g)
        return Task(desc + q + ' Give your final integer inside <answer>...</answer>.', gold, key=desc + q,
                    meta=dict(kind=kind))

    def solver_prompt(self, task):
        return [dict(role='user', content=task.question)]

    def grade(self, task, response):
        s = last_tag(response)
        s = s if s is not None else response.strip()
        value = int(s) if re.fullmatch(r'[+-]?\d+', s) else None
        ok = value is not None and value == int(task.gold)
        return Grade(float(ok), ok, value)

    def holdout_task(self, row):
        q = row['question'].replace('You need to format your answer as a float number.', 'The answer is a whole number.')
        return Task(q, int(float(row['gold'])), key=row['id'], meta=dict(id=row['id']))
