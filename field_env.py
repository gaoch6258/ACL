"""Constrained autonomous generation. Only the band comes from the environment."""
import json

from rsi.core.types import InvalidProposal, Root
from rsi.envs.ina_crux import FreeCrux, check
from rsi.envs.ina_knights import FreeKnights
from rsi.envs.set_tasks import FreeGraph, FreeMath

TYPES = {"L":"integer list","W":"word list","S":"string","D":"dictionary"}
ENVS = dict(knights=FreeKnights, crux=FreeCrux, erdos=FreeGraph, omega6=FreeMath)


def make_root(env, band, seed):
    if env.name == "knights":
        spec = env.spec.replace("3-7", str(band)) + f" Exactly {band} speakers. Use a mix of positive and negative references."
    elif env.name == "crux":
        spec = env.spec + f"\nRequired input type {band} ({TYPES[band]})."
    elif env.name == "erdos":
        kind, low, high = band
        spec = (f'Create a simple undirected graph. Write {{"n":number,"edges":[[u,v],...]'
                + (',"node":vertex' if kind=="triangles" else '') + '}. '
                + f'Choose n from {low} to {high}, vertices 0 through n-1. Query is {kind}. '
                + ('Connect all vertices. ' if kind=="diameter" else '')
                + 'No loops or duplicate edges. Choose all edges yourself.')
    else:
        spec = next(line for line in env.spec.splitlines() if line.startswith(band+" "))
        spec += " Write only the data array. Omit the family name."
    prompt = ("Create a new problem. Aim for a student who can solve it sometimes with reasoning "
              "but rarely by guessing. Vary structure and values. Return one compact JSON line only. "
              + spec)
    return Root(prompt,seed=seed,meta={"band":band,"family":band})


def build(env, root, text):
    band = root.meta["band"]
    try:
        obj = json.loads(text.strip())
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
    except (TypeError,ValueError,KeyError,IndexError,OverflowError,RecursionError) as e:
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
    prompts = [policy.render([dict(role="user",content=t.root.instruction)]) for t in roots]
    for attempt in range(24):
        pending = [i for i,t in enumerate(roots) if len(t.children)<t.budget]
        if not pending:
            break
        gens = [Gen(prompts[i],8 if attempt<2 else 16,cfg.propose.problem_max_tokens,
                    temperature=cfg.propose.temperature) for i in pending]
        for i, batch in zip(pending,policy.generate(gens),strict=True):
            t = roots[i]
            for ids,text,trunc in batch:
                counts[i]["draws"]+=1
                counts[i]["tokens"]+=len(ids)
                action=Action(prompts[i],ids,text,None,True,trunc,"problem")
                child=Node("problem",1,1,[],t.root,t,text,[action])
                try:
                    clean=text.strip()
                    if clean.startswith("```") and clean.endswith("```"):
                        clean=clean[3:-3].removeprefix("json").strip()
                    child.task=build(env,t.root,clean)
                except InvalidProposal as exc:
                    counts[i]["invalid"]+=1
                    child.kind,child.reason="invalid",str(exc)
                    if ids and len(invalid[i])<8:
                        invalid[i].append(child)
                    continue
                if child.task.key in seen:
                    counts[i]["duplicate"]+=1
                elif len(t.children)<t.budget:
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
