"""Training-only lineage and model-directed graph transformations."""
import os, random
from collections import Counter
from omega_lineage import START
from field_budget import BANDS

def variant():
    arm = os.environ.get("INA_FAMILY")
    if arm not in ("uniform","feedback"):
        raise RuntimeError("require explicit family arm")
    return arm

def family(band):
    return band[0] if isinstance(band,(list,tuple)) else band

def seeds(bench, k):
    if bench=="omega6":
        return [[k,x] for x in START[k]]
    def graph(n, edges, node):
        x=dict(n=n,query=k,edges=edges)
        if k=="triangles":
            x["node"]=node
        return x
    return [graph(6,[[0,1],[0,2],[1,2],[2,3],[4,5]],2),
            graph(7,[[0,2],[2,4],[1,2],[0,1],[1,4],[3,5]],1)]

def choose(pool, arm, r):
    # The random exploration root is identical for identical input in both arms.
    rng=random.Random(f"lineage-17-{r}")
    first=rng.choice(pool)
    others=[t for t in pool if t["key"]!=first["key"]]
    if not others:
        raise RuntimeError("no distinct second-generation training root")
    tier="uniform"
    if arm=="feedback":
        for lo,label in ((3,"boundary"),(1,"mixed")):
            options=[t for t in others if lo<=t["hits"]<=8-lo]
            if options:
                tier,others=label,options
                break
    second=rng.choice(others)
    return [first,second],tier

def advance(memory,r,band,roots,pool,remaining):
    k=family(band)
    bench="erdos" if isinstance(band,tuple) else "omega6"
    bands=BANDS[bench]
    step=3 if bench=="erdos" else 6
    kind=lambda x:x["query"] if bench=="erdos" else x[0]
    if r==1:
        memory.family_parents={}
    bank=memory.family_parents
    assert all(kind(x)==k for x in roots) and all(kind(t["obj"])==k for t in pool)
    if k in bank:
        assert bank[k]==(r-step,roots)
    elif r>1:
        assert roots==seeds(bench,k)
    selected,tier=choose(pool,variant(),r)
    children=[x["obj"] for x in selected]
    bank[k]=(r,children)
    key=family(bands[r%len(bands)])
    nxt=[] if not remaining else bank[key][1] if key in bank else seeds(bench,key)
    return nxt,dict(family=k,source_round=max(0,r-step),arm=variant(),tier=tier,
                    selected=[x["key"] for x in selected],hits=[x["hits"] for x in selected])

def expand_graph(data, band, prior):
    if not isinstance(data,dict):
        raise ValueError("graph")
    k,lo,hi=band
    n=data["n"]
    if type(n)!=int or not lo<=n<=hi or data.get("query",k)!=k:
        raise ValueError("graph band")
    if set(data)-{"n","query","node","edges","parent","drop","add","paths","cliques"}:
        raise ValueError("graph fields")
    obj={"n":n,"query":k}
    if k=="triangles":
        obj["node"]=data["node"]
    def edge(pair,limit):
        if (not isinstance(pair,list) or len(pair)!=2 or pair[0]==pair[1]
            or not all(type(i)==int and 0<=i<limit for i in pair)):
            raise ValueError("invalid graph edge")
        return tuple(sorted(pair))
    edges=set()
    parent=None
    if "parent" in data:
        p=data["parent"]
        if type(p)!=int or not 0<=p<len(prior) or "edges" in data:
            raise ValueError("parent")
        parent=prior[p]["obj"]
        edges.update(tuple(sorted(x)) for x in parent["edges"])
        for x in data.get("drop",[]):
            edges.remove(edge(x,parent["n"]))
        if any(max(x)>=n for x in edges):
            raise ValueError("drop edges of removed vertices")
    elif "drop" in data:
        raise ValueError("missing parent")
    def add(pair):
        e=edge(pair,n)
        if e in edges:
            raise ValueError("duplicate edge")
        edges.add(e)
    for key in ("edges","add"):
        for x in data.get(key,[]):add(x)
    for key in ("paths","cliques"):
        for vertices in data.get(key,[]):
            if type(vertices)!=list or not 2<=len(vertices)<=n or len(set(vertices))!=len(vertices):
                raise ValueError("vertex list")
            for j,u in enumerate(vertices[:-1]):
                for v in vertices[j+1:j+2 if key=="paths" else n]:
                    add([u,v])
    if len(edges)>128 or not (set(data)&{"edges","add","parent","paths","cliques"}):
        raise ValueError("graph payload")
    obj["edges"]=[list(x) for x in sorted(edges)]
    if parent==obj:
        raise ValueError("unchanged parent")
    return obj

def graph_prompt(k,lo,hi):
    hint={"diameter":"Keep it connected. Try shortcuts, branches or a longer chain.",
          "triangles":'Include "node" for the queried vertex. Vary its neighbours and edges between them.',
          "components":"Vary bridges and disconnected subgraphs. Isolated vertices count."}[k]
    return (f'Create a new {k} problem. Choose n={lo}..{hi}, vertices 0 through n-1. '+hint+
            ' Use compact JSON. Write n then either "edges":[[u,v],...] or "parent":0 to edit the first problem in your attempts '
            '(numbered from zero), with optional "drop":[[u,v],...] and "add":[[u,v],...]. '
            'You may use "paths":[[u,v,w,...]] for consecutive edges or "cliques":[[u,v,w,...]] for all pairs. '
            'No duplicate edges or loops. On resizing, explicitly drop edges touching removed vertices. '
            'Try an edit that changes the answer or a distracting edit that preserves it. No solution.')

def validate(rows,arm):
    for r,z in enumerate(rows,1):
        meta=z["lineage"]
        k=family(z["band"])
        assert meta["arm"]==arm and meta["family"]==k
        period=3 if isinstance(z["band"],list) else 6
        assert meta["source_round"]==max(r-period,0)
        roots=[a["key"] for a in z["roots"][0]]
        assert all([a["key"] for a in g]==roots for g in z["roots"])
        if r>period:assert roots==rows[r-period-1]["lineage"]["selected"]
        pool=[t for b in z["sets"] if b["depth"]==2 for t in b["items"]]
        ts,tier=choose(pool,arm,r)
        assert [t["key"] for t in ts]==meta["selected"] and tier==meta["tier"]
        for b in z["sets"]:
            for t in b["items"]:
                assert 0<=t["consensus"]<=t["parse_count"]<=8
                assert t["q"]==t["hits"]*(8-t["hits"])/16

def reference_pool(pool,r):
    # One entry per question, carrying only observed training success counts.
    return list({t["key"]:dict(key=t["key"],obj=t["obj"],hits=t["hits"],round=r)
                 for t in pool}.values())

def references(bank,arm,r,agent):
    if not bank:return [],"cold"
    rng=random.Random(f"independent-17-{r}-{agent}")
    choices=rng.sample(bank,len(bank))
    extras=choices[:3]
    options=choices[3:]
    if not options:return extras,"limited"
    tier="uniform"
    if arm=="feedback":
        for lo,label in ((3,"boundary"),(1,"mixed")):
            eligible=[t for t in options if lo<=t["hits"]<=8-lo]
            if eligible:
                options,tier=eligible,label
                break
    # Put the controlled slot first, even if context forces a shorter history.
    return [options[0],*extras],tier

def validate_independent(rows,arm):
    for r,z in enumerate(rows,1):
        band=z["band"]
        period=len(BANDS["erdos" if isinstance(band,list) else "omega6"])
        src=max(0,r-period)
        assert z["roots"]==[[],[],[]] and z["next_frontier"] is None
        prev=rows[src-1] if src else None
        if prev:assert prev["band"]==band
        bank=reference_pool([t for b in prev["sets"] if b["depth"]==2 for t in b["items"]],src) if src else []
        tiers=[]
        for i in range(3):
            refs,tier=references(bank,arm,r,i)
            tiers.append(tier)
            batches=[b for b in z["sets"] if b["author"]==i]
            assert [len(b["prior"]) for b in batches]==[0,1,1,1,1]
            source=next(b for b in z["sets"] if b["author"]==(i-1)%3 and b["depth"]==1)
            assert [b["prior"][0] for b in batches[1:]]==[x["key"] for x in source["items"]]
            for b in batches:
                assert b["refs"]==refs and len(b["items"])==4
                for t in b["items"]:
                    assert 0<=t["consensus"]<=t["parse_count"]<=8
                    assert t["q"]==t["hits"]*(8-t["hits"])/16
        assert z["lineage"]==dict(family=family(band),arm=arm,source_round=src,tiers=tiers)
