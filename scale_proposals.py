"""Macro-constrained INA. Both spellings condition on the same solve evidence."""
from collections import Counter
import json
import omega_coverage as cov
import omega_edits as oe
import final_three as f3

from field_env import make_root, build as validate
from field_syntax import compact, normalize, language
from set_env import build, signature, sims
from set_prompts import GOAL
from rsi.policy.policy import Gen
from rsi.core.types import Choice


def request(policy, b, root, numeric, n, slot=None, edit=False):
    prefix = ""
    if edit:
        width,choice=8,Choice(tuple("0123456789"),8)
        task=(f3.omega_prompt if b.get('f3')=='omega6' else oe.instruction)(root.meta["band"],b["target"])
    elif numeric:
        width, spec = (cov.language(root.meta["band"], slot) if slot and slot != "open" else language(root.meta["band"]))
        task = f"{spec} Create a fresh exercise. Output exactly {width} digits."
        choice = Choice(tuple("0123456789"), width)
    else:
        width, choice = 384, None
        task = root.instruction
        if slot is not None:
            task += " " + cov.HINT[root.meta["band"]] + " Make one exercise."
            if root.meta["band"] in ("rank","det"):
                task+=' Or write ["edit",source,operations]. Source is a matrix or a zero-based index in your attempts. Each operation ["r",i,j,k] adds k times row j to row i. Use "c" for columns or "entry" to add k to entry i,j. Indices start at zero, 1<=abs(k)<=9.'
        if not b["prior"]:
            task=task.replace(" or a zero-based index in your attempts","")
            if isinstance(root.meta["band"],tuple):
                task=task.split(" Write n then either")[0]+(
                    ' Write n and choose "edges":[[u,v],...], "paths":[[u,v,w,...]] for consecutive edges '
                    'or "cliques":[[u,v,w,...]] for all pairs. Design your own graph. No duplicate edges or loops. No solution.')
        prefix = root.meta["prefill"]
    if b.get('f3')=='crux' and not numeric:
        task=f3.transfer(b)+task
    if b.get('graph_edit'):
        task=f3.graph_prompt(b)
        prefix='{"edits":['
    for detail in (3, 1, 0):
        evidence = []
        for x in b["prior"]:
            row = dict(problem=x["obj"], correct_out_of_8=x["hits"])
            if detail:
                row["your_answers_correctness_count"] = x["experience"][:detail]
            evidence.append(row)
        history = [dict(problem=x["obj"], correct_out_of_8=x["hits"]) for x in b["refs"][:detail+1 if detail else 0]]
        msg = b.get("goal", GOAL) + "\n"
        if "ancestor" in b:
            msg += "Evolve this selected ancestor. Change the reasoning, do not copy. " + json.dumps(b["ancestor"],separators=(",",":")) + "\n"
        if "draft" in b:
            msg += ("Revise your draft into one new exercise. Retain the underlying skill, change the reasoning. Draft: "
                    + json.dumps(b["draft"],separators=(",",":")) + "\n")
        if history:
            msg += "Earlier training examples: " + json.dumps(history, separators=(",", ":")) + "\n"
        if evidence:
            msg += ("Improve on what you just tried. Use your mistakes or successes to design a new "
                    "problem meeting the requested constraints. Your attempts: "
                    + json.dumps(evidence, separators=(",", ":")) + "\n")
        msg += b.get("feedback","") + task
        prompt = policy.render([dict(role="user", content=msg)]) + prefix
        if len(policy.encode(prompt)) + width <= 4096:
            return Gen(prompt, n, width, choice, 0.8)
    if "ancestor" not in b and "draft" not in b and isinstance(root.meta["band"], tuple) and root.meta["band"][0] in ("diameter","components","triangles"):
        # Never refer to an invisible parent. Only parent 0 is retained in a short request.
        evidence=evidence[:1]
        msg=GOAL+"\nYour attempts (only parent 0 available): "+json.dumps(evidence,separators=(",",":"))+"\n"+task
        prompt=policy.render([dict(role="user",content=msg)])+prefix
        if len(policy.encode(prompt))+width<=4096:return Gen(prompt,n,width,choice,0.8)
    raise RuntimeError("ancestor evidence exceeds context")


def fill(policy, e, mode, band, agent, batches, reasons, stats, sampler="standard", mask_seed=0):
    root = make_root(e, band, 17)
    demo = root.meta["demo"]
    if e.name == "omega6":
        demo = [band, demo]
    if e.name == "erdos":
        demo = dict(demo, query=band[0])
    p0 = e.name == "omega6"
    for b in batches:
        if p0:
            b["needs"] = [b["target"]] if "target" in b else [*cov.SLOTS[band], "open"]
            for old in b["items"]:
                b["needs"].remove(old["target"])
        b["anchors"].append(dict(obj=demo, sig=signature(e.name, demo)))
        b["rejected"] = Counter()
    for attempt in range(12):
        jobs = [b for b in batches if len(b["items"]) < b.get("width",4)]
        if not jobs:
            return
        edit = attempt==0 and jobs[0].get("structural",False)
        assert all(bool(b.get("structural"))==bool(jobs[0].get("structural")) for b in jobs)
        numeric = attempt >= 2
        channel = "edits" if edit else "digits" if numeric else "json"
        n = 8 if not numeric else 16 if attempt == 2 else 16
        if numeric and p0:
            jobs = [(b, key) for b in jobs for key in b["needs"]]
            n = 4 if attempt == 2 else 12
        else:
            jobs = [(b, "open" if p0 else None) for b in jobs]
        if jobs[0][0].get("width") == 1:
            n = 2 if not numeric else 4 if attempt == 2 else 8
        for b,_ in jobs:
            b['graph_edit']=b.get('f3')=='erdos' and attempt==0
        gens = [request(policy, b, root, numeric, n, slot, edit) for b, slot in jobs]
        import explore
        answers=explore.draws(policy,gens,sampler,mask_seed,numeric,stats)
        for (b, slot), g, draws in zip(jobs, gens, answers, strict=True):
            pid = policy.encode(g.prompt)
            allowed = policy.allowed(g.choice) if g.choice is not None else None
            b["attempt"]=attempt
            candidates=[]
            for ids, text, trunc in draws:
                if not ids:
                    raise RuntimeError("empty proposal")
                stats[channel+"_draws"] += 1
                seq = (pid, ids, allowed)
                if edit:
                    assert len(ids)==8 and len(allowed)==10 and all(x in allowed for x in ids)
                    stats["edits_masked"] += 1
                if numeric and p0 and slot not in b["needs"]:
                    stats["digits_surplus"] += 1
                    continue
                try:
                    prelude=None
                    if b['graph_edit']:
                        stats['graph_edit_draws']+=1
                        data=f3.graph(b['draft'],json.loads('{"edits":['+text.strip()))
                    elif edit:
                        data,prelude=(f3.omega_edit if b.get('f3')=='omega6' else oe.compile_edit)(b["draft"],text)
                    else:
                        data = (cov.decode(band,slot,text) if numeric and p0 and slot!="open" else
                                compact(band, text) if numeric else
                                json.loads(root.meta["prefill"] + text.strip()))
                    if e.name=="erdos":
                        from family import expand_graph
                        restrict="only parent 0 available" in g.prompt
                        data=expand_graph(data,band,b["prior"][:1] if restrict else b["prior"])
                    if band in ("rank","det"):
                        from math_variants import transform
                        data=transform(band,data,b["prior"])
                    obj = normalize(band, data)
                    validate(e, root, json.dumps(obj))
                    if e.name == "omega6":
                        obj = [band, obj]
                    if e.name == "erdos":
                        obj["query"] = band[0]
                    t = build(e, obj, mode, seed=b.get('name_seed',17))
                    if 'name_seed' in b:
                        t['name_seed']=b['name_seed']
                    if edit:
                        t["edit_code"]=text
                    if prelude is not None:
                        oe.apply_prelude(e,t,prelude)
                    if len(policy.encode(policy.render(t["prompt"]))) + e.solver_max_tokens > 4096:
                        raise ValueError("solver context")
                except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError,
                        SyntaxError, AttributeError, AssertionError, ZeroDivisionError, UnicodeError) as exc:
                    why = ("syntax" if isinstance(exc, json.JSONDecodeError) else
                           str(exc)[:48] if isinstance(exc, ValueError) else type(exc).__name__)
                    reasons[channel + "/" + why] += 1
                    stats[channel+"_invalid"] += 1
                    b["rejected"][channel] += 1
                    if len(b["errors"]) < 4:
                        b["errors"].append(seq)
                    continue
                if len(b["items"]) >= b.get("width",4):
                    stats[channel+"_surplus"] += 1
                    continue
                if p0:
                    label = cov.matches(band, t["obj"][1], t["task"])
                    target = b["target"] if edit else slot if numeric else label if label in b["needs"] else "open"
                    if target not in b["needs"] or (target != "open" and label != target):
                        # Well-formed but out of quota: never assign an invalidity penalty.
                        stats[channel+"_offslot"] += 1
                        continue
                    t["target"] = target
                if e.name=="knights" and "avoid" not in b:
                    from ka01 import allow
                    if not allow(stats, agent, t["task"].gold):
                        continue
                if "avoid" in b:
                    from seven import motifs
                    candidates.append((b["avoid"] in motifs(e.name,t["obj"]),t,seq,text))
                    continue
                accept(b,t,seq,text,agent,e,p0,stats,channel,numeric,root)
            if candidates:
                if e.name=="knights":
                    from ka01 import allow
                    pick=next((x for x in sorted(candidates,key=lambda z:z[0]) if allow(stats,agent,x[1]["task"].gold)),None)
                    if pick is None:continue
                    hit,t,seq,text=pick
                else:
                    hit,t,seq,text=min(candidates,key=lambda z:z[0])
                outcome="fallback" if hit else "switched" if candidates[0][0] else "clear"
                t.update(mask=b["avoid"],mask_result=outcome)
                stats["mask_"+outcome]+=1
                stats[channel+"_surplus"]+=len(candidates)-1
                accept(b,t,seq,text,agent,e,p0,stats,channel,numeric,root)


def accept(b,t,seq,text,agent,e,p0,stats,channel,numeric,root):
    attempt=b["attempt"]
    if p0:
        target=t["target"]
        b["needs"].remove(target)
        stats["slot_"+target] += 1
    sim = [sims(e.name, t, x) for x in b["anchors"]]
    dup = any(sims(e.name, t, x)[2] or t["key"] == x["key"] for x in b["items"])
    t.update(author=agent, seq=seq, copy=dup or any(z[2] for z in sim),
             valid=True, reference_similarity=max((z[1] for z in sim),default=0.0),
             attempt=attempt, neighbors=[], dup=dup)
    if b.get('f3')=='omega6' and channel=='edits':
        stats['f3_accepted_'+t['obj'][0]]+=1
    if b.get('graph_edit'):
        stats['graph_edit_accepted']+=1
        stats['graph_edit_inspired' if b['prior'] else 'graph_edit_self']+=1
    elif e.name=="erdos":
        edit="parent"  in (json.loads(root.meta["prefill"]+text.strip()) if not numeric else {})
        stats["edited" if edit else "fresh"]+=1
        if edit:
            ref=b["prior"][json.loads(root.meta["prefill"]+text.strip())["parent"]]
            stats["answer_changed" if ref["task"].gold!=t["task"].gold else "answer_preserved"]+=1
    b["items"].append(t)
    stats[channel+"_accepted"] += 1
