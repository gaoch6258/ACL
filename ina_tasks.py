"""Task interfaces for the two INA protocols. The solver never sees a proposal or prior attempts."""

import json
import random
from pathlib import Path
from rsi.envs.ina_knights import FreeKnights
from rsi.envs.ina_crux import FreeCrux
from rsi.envs.omega import Omega6
from rsi.envs.base import payload, last_boxed_int
from rsi.core.types import Root

SIZES = {
    "knights": {"test": 500},
    "crux": {"test": 800},
    "omega6": {"test_in": 600, "test_out": 300},
}
ENVS = {"crux": FreeCrux, "omega6": Omega6, "knights": FreeKnights}


def create(bench, data):
    return ENVS[bench](family="grammar" if bench == "crux" else None, data_dir=data)


def seed(bench):
    obj = {
        "knights": [["and", 2, -3], -1, 2],
        "omega6": {"family": "gcd", "raw": "[6,[2,3,2]]", "round": 1},
        "crux": {"input": [4, 1, 7, 2], "ops": ["reverse"]},
    }[bench]
    return [dict(id="seed", obj=obj)]


def modes(env):
    if env.name == "crux":
        return ("code_o", "code_i", "code_f")
    if env.name == "omega6":
        return env.families
    return ("knights",)


def proposal_root(env, mode, r):
    if mode == "knights":
        return env.root(random.Random(17))
    return env.family_root(mode, random.Random(f"omega-ina/{r}"))


def problem(env, obj):
    if env.name == "knights":
        task = env.build(Root(""), obj)
    else:
        root = proposal_root(env, obj["family"], obj["round"])
        task = env.compile(root, obj["raw"])
    task_prompt = env.solver_prompt(task)
    # Preserve the native raw chat template for Knights and the user message for OMEGA6.
    return dict(obj=obj, task=task, mode=env.name, prompt=task_prompt, key=task.key)


def parse(env, text, mode, r):
    if env.name == "knights":
        obj = payload(text)
    else:
        raw = (
            text.strip()
            if mode == "polygon"
            else json.dumps(payload(text), separators=(",", ":"))
        )
        obj = dict(family=mode, raw=raw, round=r)
    return problem(env, obj)


def propose(env, root, mode, parent, r, a, key, attempt):
    rng = random.Random(f"variation/{r}/{a}/{key}/{attempt}")
    context = ""
    if parent is not None:
        # Present the verified question (not a hidden solution vector or its answer key).
        context = (
            "\nYou attempted this problem:\n"
            + parent["task"].question
            + "\nYour 8 final answers, counts and verification results: "
            + json.dumps(parent["experience"], ensure_ascii=True, separators=(",", ":"))
            + "\nUse that experience to improve or reinterpret the exercise for the next student. "
            "Adapt the idea to the requested task even when the topic changes.\n"
        )
        if env.name == "knights":
            context += (
                "Previous statements in speaker order: "
                + json.dumps(parent["obj"])
                + "\n"
            )
    hint = "Write one new problem. Vary the content. Provide only the requested output."
    if mode == "knights":
        hint += ' Example JSON syntax: [["and",2,-3],-1,2]. Use fresh statements. An array with N entries must refer only to speakers 1 through N.'
        if attempt:
            n = rng.randint(3, 7)
            hint += f' Try {n} people. A reliable construction starts with ["or",2,-2], then each later speaker can affirm or deny an earlier speaker. Choose the signs and dependencies yourself.'
    elif root.choice:
        hint += (
            " Reply with exactly "
            + str(root.choice.length)
            + " uppercase letters and no other text."
        )
    else:
        examples = {
            "gcd": "[8,[1,3,2]]",
            "factors": "[2,3,5,11]",
            "det": "[[1,-2],[3,5]]",
            "rank": "[[2,4,6],[1,2,3]]",
            "linear2": "[[[2,1],[1,-1]],[4,2]]",
        }
        hint += " A syntax example is " + examples[mode] + ". Change multiple numbers."
        if attempt:
            suggestion = rng.choice([2, 3, 5, 7, 11, 13, 17, 19])
            hint += f" For variety, try including {suggestion}. Keep numbers small."
    return context + root.instruction + "\n" + hint
