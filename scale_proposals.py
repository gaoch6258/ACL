"""Macro-constrained INA. Both spellings condition on the same solve evidence."""
from collections import Counter
import json
from ina_study import guidance

from field_env import make_root, build as validate
from field_syntax import compact, normalize, language
from set_env import build, signature, sims
from set_prompts import GOAL
from rsi.policy.policy import Gen
from rsi.core.types import Choice


def request(policy, b, root, numeric, n):
    prefix = ""
    if numeric:
        width, spec = language(root.meta["band"])
        task = f"{spec} Create a fresh exercise. Output exactly {width} digits."
        choice = Choice(tuple("0123456789"), width)
    else:
        width, choice = 384, None
        task = root.instruction
        prefix = root.meta["prefill"]
    for detail in (3, 1, 0):
        evidence = []
        for x in b["prior"]:
            row = dict(problem=x["obj"], correct_out_of_8=x["hits"])
            if detail:
                row["your_answers_correctness_count"] = x["experience"][:detail]
            evidence.append(row)
        history = [dict(problem=x["obj"], correct_out_of_8=x["hits"]) for x in b["refs"][:detail+1 if detail else 0]]
        msg = GOAL + "\n"
        if history:
            msg += "Earlier training examples: " + json.dumps(history, separators=(",", ":")) + "\n"
        if evidence:
            msg += ("Improve on what you just tried. Use your mistakes or successes to design a new "
                    "problem meeting the requested constraints. Your attempts: "
                    + json.dumps(evidence, separators=(",", ":")) + "\n")
        if b.get("study") == "edit":
            msg += guidance(root.meta["band"], evidence, history, numeric)
        if "parent_index" in b:
            msg += "Revise the single problem you just attempted using its feedback. Preserve a meaningful link to it. "
        msg += task
        prompt = policy.render([dict(role="user", content=msg)]) + prefix
        if len(policy.encode(prompt)) + width <= 4096:
            return Gen(prompt, n, width, choice, 0.8)
    raise RuntimeError("ancestor evidence exceeds context")


def fill(policy, e, mode, band, agent, batches, reasons, stats):
    root = make_root(e, band, 17)
    demo = root.meta["demo"]
    if e.name == "omega6":
        demo = [band, demo]
    if e.name == "erdos":
        demo = dict(demo, query=band[0])
    for b in batches:
        b["anchors"].append(dict(obj=demo, sig=signature(e.name, demo)))
        b["rejected"] = Counter()
    paired = batches[0].get("study") == "peritem" and batches[0]["depth"] == 2
    quota = 1 if paired else 4
    if paired:
        # Keep the same four-child credit group, retry pool and similarity anchors.
        # Each request only sees its own parent's solver evidence.
        slots = []
        for b in batches:
            assert len(b["prior"]) == 4
            b["slots"] = []
            for k,parent in enumerate(b["prior"]):
                slot = dict(b, prior=[parent], parent_index=k, items=[])
                slot.pop("slots")
                slots.append(slot)
                b["slots"].append(slot)
    else:
        slots = batches
    for attempt in range(12):
        jobs = [b for b in slots if len(b["items"]) < quota]
        if not jobs:
            break
        numeric = attempt >= 2
        channel = "digits" if numeric else "json"
        n = 8 if not numeric else 16 if attempt == 2 else 32
        if paired:
            n //= 4
        gens = [request(policy, b, root, numeric, n) for b in jobs]
        for b, g, draws in zip(jobs, gens, policy.generate(gens), strict=True):
            pid = policy.encode(g.prompt)
            allowed = policy.allowed(g.choice) if numeric else None
            for ids, text, trunc in draws:
                if not ids:
                    raise RuntimeError("empty proposal")
                stats[channel+"_draws"] += 1
                seq = (pid, ids, allowed)
                try:
                    data = (compact(band, text) if numeric else
                            json.loads(root.meta["prefill"] + text.strip()))
                    obj = normalize(band, data)
                    validate(e, root, json.dumps(obj))
                    if e.name == "omega6":
                        obj = [band, obj]
                    if e.name == "erdos":
                        obj["query"] = band[0]
                    t = build(e, obj, mode, seed=17)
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
                if len(b["items"]) >= quota:
                    stats[channel+"_surplus"] += 1
                    continue
                sim = [sims(e.name, t, x) for x in b["anchors"]]
                dup = any(sims(e.name, t, x)[2] or t["key"] == x["key"] for x in b["items"])
                t.update(author=agent, seq=seq, copy=dup or any(z[2] for z in sim),
                         valid=True, reference_similarity=max((z[1] for z in sim),default=0.0),
                         attempt=attempt, neighbors=[], dup=dup)
                b["items"].append(t)
                stats[channel+"_accepted"] += 1
    if paired:
        for b in batches:
            for slot in b.pop("slots"):
                if len(slot["items"])!=1:
                    raise RuntimeError("missing paired child after all proposal tries")
                t=slot["items"][0]
                dup=any(sims(e.name,t,x)[2] or t["key"]==x["key"] for x in b["items"])
                t.update(parent_index=slot["parent_index"], parent_key=slot["prior"][0]["key"],
                         dup=dup, copy=dup or t["copy"])
                b["items"].append(t)
