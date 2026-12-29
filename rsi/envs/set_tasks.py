import json, re
from .base import integer
from .erdos import Erdos
from .omega import Omega6
from .ina_crux import check, Open
from rsi.core.types import Task


class FreeGraph(Open, Erdos):
    spec = """Create a whole simple undirected graph. Output {"n":number,"edges":[[u,v],...],"query":"diameter"}.
Choose n=4..36, vertices numbered 0 to n-1. No duplicate edges or self loops. You choose ALL edges.
Choose query "diameter" (connected only), "components" or "triangles" (also include "node":vertex).
Vary graph topology and query. Use concise JSON."""

    def build(self, root, obj):
        import networkx as nx

        n = integer(obj["n"], 4, 36)
        edges = obj["edges"]
        check(type(edges) is list and len(edges) <= n * (n - 1) // 2, "edges")
        g = nx.Graph()
        g.add_nodes_from(range(n))
        for pair in edges:
            check(type(pair) is list and len(pair) == 2, "pair")
            u, v = [integer(x, 0, n - 1) for x in pair]
            check(u != v and not g.has_edge(u, v), "simple graph")
            g.add_edge(u, v)
        blind = getattr(self,"unlabeled_training",False)
        kind = obj["query"]
        if kind == "triangles":
            t = integer(obj["node"], 0, n - 1)
            q, gold = f"How many triangles include node {t}?", None if blind else nx.triangles(g, t)
        elif kind == "diameter":
            check(nx.is_connected(g), "disconnected diameter")
            q, gold = "What is the diameter?", None if blind else nx.diameter(g)
        else:
            check(kind in ("connected_component_number", "components"), "query")
            kind = "connected_component_number"
            q, gold = (
                "How many connected components are there?",
                None if blind else nx.number_connected_components(g),
            )
        edges = sorted(tuple(sorted(e)) for e in g.edges)
        key = f"Undirected graph with all nodes 0 through {n - 1}. Edges: {edges}. " + q
        return Task(
            key + " Give your final integer inside <answer>...</answer>.",
            gold,
            key,
            meta=dict(kind=kind, n=n),
        )


class FreeMath(Open, Omega6):
    spec = """Choose one of six math families yourself. Output ["family",data]. Vary family, difficulty and values.
gcd data [positive factor,[1-15 positive Euclidean quotients, last >=2]], both operands <=10^10.
factors data list of 2-10 primes with >=2 distinct, each prime <=10^6 and product <=10^12.
det data square integer matrix size 2..6 entries -200..200.
rank data integer matrix 2..6 rows and columns, entries -1000..1000.
linear2 data [invertible integer matrix size 2..4,integer solution vector], entries -30..30, solution -50..50.
polygon data ["max","RBBRRB"] or ["fixed","RBRBB",2] or ["count","RB??R"]. Choose 4-14 colors with R and B, up to 8 ? only for count. Shift in 0..n-1 for fixed. Optionally append "BR" to ask about blue landing on red."""

    def build(self, root, row):
        check(type(row) is list and len(row) == 2 and row[0] in self.families, "family")
        f, obj = row
        if f != "polygon":
            task = self.parts[f].compile(root, json.dumps(obj))
        else:
            check(type(obj) is list and len(obj) in (2, 3, 4), "polygon")
            reverse=obj[-1]=="BR"
            if reverse:obj=obj[:-1]
            mode, pattern = obj[:2]
            check(
                mode in ("max", "fixed", "count") and len(obj) == 2 + (mode == "fixed"),
                "mode",
            )
            check(
                type(pattern) is str
                and re.fullmatch("[RB?]{4,14}", pattern)
                and (mode == "count" or "?" not in pattern),
                "colors",
            )
            # Use original grader directly on model values, no generated candidate menu.
            n = len(pattern)
            shift = integer(obj[2], 0, n - 1) if mode == "fixed" else 0
            task = self.parts[f].score_pattern(mode, n, pattern, shift,reverse)
        task.meta["family"] = f
        check(task.key.startswith(f + ":"), "family key")
        return task
