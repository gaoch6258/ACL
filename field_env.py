"""Constrained autonomous generation. Only the band comes from the environment."""
import json

from rsi.core.types import InvalidProposal, Root
from field_syntax import compact_request,compact,normalize
from rsi.envs.ina_crux import FreeCrux, check
from rsi.envs.ina_knights import FreeKnights
from rsi.envs.set_tasks import FreeGraph, FreeMath

TYPES = {"L":"integer list","W":"word list","S":"string","D":"dictionary"}
ENVS = dict(knights=FreeKnights, crux=FreeCrux, erdos=FreeGraph, omega6=FreeMath)


def make_root(env, band, seed):
    if env.name == "knights":
        # A concrete serialization example. Never reuse it as a training exercise.
        demo=[["if",-2,3],["or",1,-3],["and",-1,2],["iff",3,2],-4,["or",5,-4],["if",-6,5]][:band]
        spec=(f"Exactly {band} people numbered 1 to {band}. A knight tells the truth and a knave lies. "
              "Write their statements in order as a JSON list. Each statement is a signed integer "
              "(2 means person 2 is a knight, -1 means person 1 is a knave) or [operator,left,right] "
              'where operator is "and","or","if","iff" and each operand is a statement. '
              "Use at least one operator. Require a unique solution. No separate names, IDs or answers. "
              f"Shape only, do not copy: {json.dumps(demo)}. "
              f"Now write exactly {band} new statements in one list.")
    elif env.name == "crux":
        from rsi.envs.ina_crux import GRAMMAR
        demo,description={
            "L":({"input":[-3,8,1,4],"ops":["reverse","prefix","sum"]},"1-12 integers from -50 to 50"),
            "W":({"input":["tea","rain","oak"],"ops":["bylen","initials"]},"1-12 short ASCII words"),
            "D":({"input":{"pen":7,"mug":-2},"ops":["values","sort"]},"1-10 short ASCII word keys with integer values -50 to 50"),
            "S":({"input":"Old red fox","ops":["split","reverse","join"]},"a nonempty ASCII string up to 32 characters")
        }[band]
        spec=(f"Build a Python output prediction exercise. Required input: {TYPES[band]} ({description}). "
              "Choose 1 to 6 operations. Start at the input type and follow these allowed transitions. "
              "L=integer list, W=word list, S=string, D=dictionary, I=integer.\n"+GRAMMAR+
              "\nUse exact names only. For an operation with (k) or (s), omit parentheses in its name "
              'and add one JSON field "k" (integer -10 to 10) or "s" (1-8 characters). '
              f"Format example, do not copy: {json.dumps(demo)}. "
              f"Write new input data of type {band} and a different valid pipeline. No code.")
    elif env.name == "erdos":
        kind, low, high = band
        demo={"n":max(6,low),"edges":[[0,1],[0,3],[1,3],[2,3],[3,4],[4,5]]+[[x-1,x] for x in range(6,low)]}
        if kind=="triangles":
            demo["node"]=3
        spec = (f'Create a simple undirected graph. Write {{"n":number,"edges":[[u,v],...]'
                + (',"node":vertex' if kind=="triangles" else '') + '}. '
                + f'Choose n from {low} to {high}, vertices 0 through n-1. Query is {kind}. '
                + ('Connect all vertices. ' if kind=="diameter" else '')
                + 'No loops or duplicate edges. Choose all edges yourself.')
    else:
        demo=dict(gcd=[9,[2,1,4]],factors=[2,3,3,11],det=[[3,2],[-1,4]],rank=[[1,4,2],[2,8,4]],
                  linear2=[[[3,5],[2,-1]],[4,-2]],polygon=["count","BR?RRB"])[band]
        spec = next(line for line in env.spec.splitlines() if line.startswith(band+" "))
        spec += " Write only the data array. Omit the family name."
    if env.name=="erdos":
        from family import graph_prompt
        spec=graph_prompt(kind,low,high)
    if env.name=="omega6":
        spec+=f"\nFormat example, do not copy: {json.dumps(demo)}. Create new values. Only output compact JSON."
    prompt = ("Create a new problem. Aim for a student who can solve it sometimes with reasoning "
              "but rarely by guessing. Vary structure and values. Return one compact JSON line only. "
              + spec)
    meta={"band":band,"family":band}
    meta["demo"]=demo
    meta["prefill"]={"knights":"[","omega6":"[","crux":'{"input":',"erdos":'{"n":'}[env.name]
    return Root(prompt,seed=seed,meta=meta)


def build(env, root, text):
    band = root.meta["band"]
    try:
        obj = normalize(band,json.loads(text.strip()))
        check(obj!=root.meta.get("demo"),"copied format example")
        if env.name=="knights":
            check(type(obj) is list and len(obj)==band, "speaker count")
            check(any(isinstance(s,list) for s in obj), "no operator")
        elif env.name=="crux":
            x = obj["input"]
            kind = ("D" if type(x) is dict else "S" if type(x) is str else
                    "L" if type(x) is list and all(type(y) is int for y in x) else "W")
            check(kind==band, "input type")
        elif env.name=="erdos":
            kind, low, high = band
            check(low<=obj["n"]<=high and obj.get("query",kind)==kind, "graph band")
            obj["query"]=kind
        elif env.name=="omega6":
            obj = [band,obj]
        task = env.build(root,obj)
        task.meta["band"]=band
        return task
    except InvalidProposal:
        raise
    except (TypeError,ValueError,KeyError,IndexError,AttributeError,OverflowError,RecursionError) as e:
        raise InvalidProposal("malformed payload") from e


def generate_round(env, policy, cfg, rng, index, questions):
    from collections import Counter
    from field_budget import schedule
    from rsi.core.types import Action
    from rsi.propose.tree import Node
    from rsi.policy.policy import Gen

    plan = schedule(env.name, cfg.run.seed)
    start = (index-1)*4
    assert questions == sum(k for _,k in plan[:start])
    roots = [Node("root",k,0,[],make_root(env,band,rng.getrandbits(32)))
             for band,k in plan[start:start+4]]
    assert len(roots)==4
    seen = set()
    invalid = [[] for _ in roots]
    counts = [Counter() for _ in roots]
    prompts = [policy.render([dict(role="user",content=t.root.instruction)])+t.root.meta.get("prefill","") for t in roots]
    for attempt in range(12):
        pending = [i for i,t in enumerate(roots) if len(t.children)<t.budget]
        if not pending:
            break
        numeric = attempt>=2
        if numeric:
            gens=[compact_request(roots[i].root.meta["band"],policy,16 if attempt==2 else 32,
                                  cfg.propose.temperature) for i in pending]
        else:
            gens=[Gen(prompts[i],8,cfg.propose.problem_max_tokens,
                      temperature=cfg.propose.temperature) for i in pending]
        for i,gen,batch in zip(pending,gens,policy.generate(gens),strict=True):
            t = roots[i]
            for ids,text,trunc in batch:
                counts[i]["draws"]+=1
                counts[i]["tokens"]+=len(ids)
                action=Action(gen.prompt,ids,text,gen.choice,True,trunc,"problem")
                child=Node("problem",1,1,[],t.root,t,text,[action])
                try:
                    clean=t.root.meta.get("prefill","")+text.strip()
                    if clean.startswith("```") and clean.endswith("```"):
                        clean=clean[3:-3].removeprefix("json").strip()
                    if numeric:
                        counts[i]["numeric_draws"]+=1
                        clean=json.dumps(compact(t.root.meta["band"],text))
                        child.text=clean
                    child.task=build(env,t.root,clean)
                except InvalidProposal as exc:
                    counts[i]["invalid"]+=1
                    if counts[i]["invalid"]==1 and attempt in (0,1):
                        print("FIELD_REJECTION",t.root.meta["band"],str(exc),repr(text[:220]),flush=True)
                    child.kind,child.reason="invalid",str(exc)
                    if ids and len(invalid[i])<8:
                        invalid[i].append(child)
                    continue
                if child.task.key in seen:
                    counts[i]["duplicate"]+=1
                elif len(t.children)<t.budget:
                    if numeric:counts[i]["numeric_accepted"]+=1
                    t.children.append(child)
                    seen.add(child.task.key)
                else:
                    counts[i]["surplus"]+=1
    for i,t in enumerate(roots):
        if len(t.children)!=t.budget:
            raise RuntimeError(f"no legal coverage for {t.root.meta}: {counts[i]}, reasons={[x.reason for x in invalid[i]]}")
        # Keep Direct's invalid loss, capped at the original eight proposals per root.
        t.children.extend(invalid[i][:8-t.budget])
    return roots,[dict(band=t.root.meta["band"],accepted=t.budget,**c) for t,c in zip(roots,counts)]
