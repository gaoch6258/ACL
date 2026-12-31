"""Model-authored OMEGA edits. No held-out inputs, labels or score statistics."""
import json
from copy import deepcopy
from functools import lru_cache

LARGE = {"O1", "O2", "O5"}
EDIT = {"O2", "O3", "O4", "O5", "O6"}
FEEDBACK = {"O4", "O5"}
ARMS = {f"O{i}": (True, False, True) for i in range(1, 8)}

GUIDE = {
    "gcd": "Change the scale and quotient path. First four digits + 1 give a new common factor. Digit 5 selects a quotient, 6 sets it to 2..11. Digit 7 selects a second quotient, 8 sets it to 2..11.",
    "factors": "Replace a distinct prime (digit 1 selects in ascending order) by the prime whose zero-based index is digits 2-4. If digit 5 is odd, also replace its successor using digits 6-8. Preserve multiplicities. Keep the product <= 10^12.",
    "det": "Digit 1 selects 0-3 block upper triangular, 4-6 triangular or 7-9 general. Digit 2 sets block split. Digit 3 sets a nonzero diagonal magnitude. Digits 4-6 choose target and source rows and signed multiplier for a row addition. Last two digits select columns to add.",
    "rank": "Select row vs column by digit 1 parity, then target and source by digits 2-3, and signed multiplier by digit 4. Repeat with digits 5-8. A last digit 0 instead replaces the target by a multiple of the source. Preserve the required rank class.",
    "linear2": "Hide a right-hand side (digit 1 selects equation) behind one or two auxiliary equations (digit 2 parity). Digits 3-5 give the intermediate integer, 6-7 set positive multipliers, 8 selects a signed shift. The student must substitute before solving.",
    "polygon": "First two digits set size to 4 + code mod 11. Repeat or crop the draft's colors, then flip the vertices selected by digits 3-5. Digit 6 reverses color roles if odd. Digits 7-8 set the rotation for fixed or the position of an unknown for count."
}

def instruction(band, target):
    return ("Edit only the draft data, keeping its family and target class " + target +
            ". Write exactly eight decimal digits as an edit program, no other text. "
            "Indices are zero based modulo the available choices. " + GUIDE[band])

@lru_cache(None)
def prime_table():
    from sympy import primerange
    return tuple(primerange(2, 7920))

def combine(m, col, i, j, strength, replace=False):
    if col:
        m = [list(z) for z in zip(*m)]
    i, j = i % len(m), j % len(m)
    if j == i:
        j = (i + 1) % len(m)
    k = strength - 5 or 1
    m[i] = [(0 if replace else a) + k*b for a, b in zip(m[i], m[j])]
    return [list(z) for z in zip(*m)] if col else m

def compile_edit(draft, text):
    if len(text) != 8 or not text.isascii() or not text.isdigit():
        raise ValueError("invalid edit code")
    d = list(map(int, text))
    family, x = deepcopy(draft)
    prelude = None
    if family == "gcd":
        x[0] = 1 + int(text[:4])
        for i in (4, 6):
            x[1][d[i] % len(x[1])] = 2 + d[i+1]
    elif family == "factors":
        ps = sorted(set(x))
        i = d[0] % len(ps)
        repl = {ps[i]: prime_table()[int(text[1:4])]}
        if d[4] % 2:
            repl[ps[(i+1) % len(ps)]] = prime_table()[int(text[5:])]
        x = [repl.get(v,v) for v in x]
        if len(set(x)) != len(ps):
            raise ValueError("factor collision")
    elif family == "det":
        k = 1 + d[1] % (len(x)-1)
        for i, row in enumerate(x):
            for j in range(len(row)):
                if (d[0] < 4 and j < k <= i) or (4 <= d[0] < 7 and j < i):
                    row[j] = 0
            row[i] = (d[2]+1) * (-1 if row[i] < 0 else 1) if i == d[1]%len(x) or not row[i] else row[i]
        x = combine(x, False, *d[3:6])
        x = combine(x, True, d[6], d[7], 6)
    elif family == "rank":
        x = combine(x, d[0]%2, *d[1:4])
        x = combine(x, d[4]%2, *d[5:], replace=d[7]==0)
    elif family == "linear2":
        prelude = (d[0]%len(x[0]), d[1]%2, int(text[2:5]), d[5]+2, d[6]+1, d[7]-5)
    elif family == "polygon":
        n = 4 + int(text[:2]) % 11
        colors = list((x[1]*4)[:n])
        for i in d[2:5]:
            j = i % n
            colors[j] = {"R":"B","B":"R","?":"?"}[colors[j]]
        if x[0]=="count":
            colors[int(text[6:])%n] = "?"
        if colors.count("?")>8:
            raise ValueError("too many unknowns")
        x[1] = "".join(colors)
        if x[0]=="fixed":
            x[2] = 1 + int(text[6:]) % (n-1)
        if d[5]%2:
            if x[-1]=="BR":
                x.pop()
            else:
                x.append("BR")
    else:
        raise ValueError("unknown edit family")
    if prelude is None and x == draft[1]:
        raise ValueError("unchanged draft")
    return x, prelude

def apply_prelude(env, item, prelude):
    """Triangular extension of an already checked nonsingular system."""
    from rsi.envs.omega import _letters, BOX
    from set_env import signature, sign
    m, sol = item["obj"][1]
    row, depth, value, a, b, offset = prelude
    names = _letters(m, len(m))
    u,v = [c for c in "tuvwzxyq" if c not in names][:2]
    intro = [f"{a}*{u} + ({offset}) = {a*value+offset}"]
    middle = u
    if depth:
        intro.append(f"{v} = {b}*{u} + ({offset})")
        value = b*value+offset
        middle = v
    eqs = []
    for j, coeff in enumerate(m):
        lhs = " + ".join(f"{w}*{x}" for w,x in zip(coeff,names)).replace("+ -","- ")
        rhs = sum(w*z for w,z in zip(coeff,sol))
        term = f"{b}*{middle} + ({rhs-b*value})" if j==row else str(rhs)
        eqs.append(lhs+" = "+term)
    task = item["task"]
    task.question = "Suppose " + ", ".join(intro) + ". Solve " + ", ".join(eqs) + f" for {names[0]}.\n\n" + BOX.strip()
    task.key = "linear2:"+task.question
    item["key"] = sign(task.key)
    item["obj"][1].append(list(prelude))
    item["prompt"] = env.solver_prompt(task)
    item["sig"] = signature(env.name,item["obj"])
    item["prelude_depth"] = 1 + depth

def remember(memory, band, seen, r):
    # Solely C's completed previous visit. One compact example per outcome class.
    rows = [t for t in seen if t["solver"]==2]
    assert len(rows)==48
    examples = []
    for kind in ("easy", "mixed", "hard"):
        sub = [t for t in rows if ("easy" if t["hits"]==8 else "hard" if not t["hits"] else "mixed")==kind]
        if sub:
            t = sub[(r//6)%len(sub)]
            examples.append(dict(task=t["obj"], hits=t["hits"], capped=t["truncated"],
                                 wrong=t["wrong"]))
    if not hasattr(memory,"omega_feedback"):
        memory.omega_feedback={}
    memory.omega_feedback[band] = dict(round=r, examples=examples)

def advice(data):
    if not data:
        return ""
    return ("Previous student C training in this family, 8 attempts per task. "
            "hits means correct, capped means length limit, wrong lists parsed wrong integers and counts. "
            "Use these results to decide whether to add a reasoning step, remove distractions or vary the structure. " +
            json.dumps(data,separators=(",",":"))+"\n")

def concise(messages):
    return [dict(x,content=("Use a short, exact derivation. Avoid repeating computations. Finish with the required boxed integer.\n"+x["content"])
                 if x["role"]=="user" else x) for x in messages]
