"""Proposer prompts contain only generated history, not holdout rows."""

import random
from ina_core import compact, DESC
from set_env import SEED

GOAL = """Teach a student through original, complementary problems. Each is tried 8 times. For fraction correct p, quality Q=4*p*(1-p): 0/8 or 8/8 scores 0, 1/8 or 7/8 scores .44, 2/8 or 6/8 scores .75, 3/8 or 5/8 scores .94, 4/8 scores 1. Aim for meaningful mistakes and partial success. Simplify a very hard idea, extend an easy one, or combine skills. Explore other structures. Exact copies are penalized. Changing only names or numbers is not diversity. Revisit a skill with a new reasoning pattern. Historical scores may be stale."""
MATH = {
    "gcd": [8, [2, 1, 4]],
    "factors": [2, 3, 5, 7],
    "rank": [[2, 4, 6], [1, 2, 3]],
    "det": [[1, -2], [3, 5]],
    "linear2": [[[2, 1], [1, -1]], [4, 2]],
    "polygon": ["max", "RBRRBB"],
}
CR = [
    SEED["crux"],
    dict(input="Hello world", ops=["split", "initials"]),
    dict(input=["a", "bbb", "CD"], ops=["lengths", "sum"]),
    dict(input={"hi": 3, "x": 2}, ops=["values", "sort"]),
]


def prompt(e, mode, refs, prior, n, rng, retry, accepted, *, coded=False):
    b = e.name
    if b == "trip" and retry >= 3:

        def fmt(o):
            return " ".join([o[0], "".join(map(str, o[1])), o[2], *o[3]])

        parts = [GOAL, "Create ONE new trip puzzle for the next student."]
        parts += [
            f"Earlier trip with {v['hits']}/8 correct: " + fmt(v["obj"]) for v in refs
        ]
        for v in prior:
            answers = "; ".join(
                f"{a[:25]} ({'right' if ok else 'wrong'}, {cnt})"
                for a, ok, cnt in v["experience"][:3]
            )
            parts.append(
                f"Improve this trip after scoring {v['hits']}/8: "
                + fmt(v["obj"])
                + ". Attempts: "
                + answers
            )
        parts += ["Already used: " + fmt(o) for o in accepted]
        if coded:
            parts.append(
                "For this missing puzzle use three cities. Write six digits from 2 through 7. "
                "Digit 1 picks the route (2=ABC, 3=ACB, 4=BAC, 5=BCA, 6=CAB, 7=CBA). "
                "Digits 2,3,4 are days in A,B,C respectively. "
                "Digit 5 picks required stays (2=A, 3=B, 4=C, 5=AB, 6=AC, 7=BC). "
                "Digit 6 picks an extra flight (2=none, 3=AB, 4=AC, 5=BA, 6=BC, 7=CA)."
            )
            return "\n".join(parts)
        parts.append(
            "Write one line. Choose 3 to 8 cities (the first letters of ABCDEFGH). Write each exactly once in travel order, without spaces. "
            "Write one digit (2 to 7) per city for days in alphabetical city order, then one or two distinct city letters together for required stays. "
            "You can add extra two-letter flights. Separate fields with spaces. "
            "Example only (invent your own):\nTrip BCA 324 C AC\n"
            "Give one different trip below. End the line immediately after the puzzle."
        )
        return "\n".join(parts)
    if b == "crux":
        examples = rng.sample(CR, 4)
        spec = (
            e.spec
            + "\nThe student will "
            + DESC[mode]
            + ". Explore other input types, including words, text and dictionaries. Syntax only:\n"
            + "\n".join(map(compact, examples))
        )
    elif b == "knights":
        spec = (
            e.spec
            + '\nA person cannot refer to an absent speaker. Try a forced statement such as ["or",2,-2] and a chain depending on earlier people. Vary the forced person, signs, operations and links. Syntax only: '
            + compact(SEED[b])
        )
    elif b == "erdos":
        spec = (
            e.spec
            + "\nUse a compact edge list and vary topology. For diameter include a spanning path. Syntax only: "
            + compact(SEED[b])
        )
    elif b == "omega6":
        spec = (
            'Each line must be ["'
            + mode
            + '",data]. '
            + next(s for s in e.spec.splitlines() if s.startswith(mode + " data"))
            + " Syntax only: "
            + compact([mode, MATH[mode]])
        )
    elif b == "trip":
        spec = (
            "Each line is [route,days,anchors,extraFlights]. Choose 3-8 cities A,B,C,... Route is a permutation string of these letters. Days are 2-7 each in alphabetical order. Anchors are a string of one or two distinct cities. Extra directed flights are two-letter strings between distinct cities. Vary durations, graph and date constraints. Syntax only: "
            + compact(SEED[b])
        )
    else:
        spec = (
            """Each line is ["program",["x1","x2","x3","x4"]]. Create four distinct short strings that reveal a string transformation, with at least two different outputs. Use a single expression or Concat(e,e). Expressions: GetToken(T,i), GetAll(T), GetFirst(T,i), ToCase(LOWER), ToCase(ALL_CAPS), Trim(), SubStr(1,2). T is WORD, NUMBER, DIGIT, ALPHANUM, LOWER or ALL_CAPS. i is 1,2 or -1. No quotation marks inside the program. Mix letters, spaces and digits. Syntax only: """
            + compact(SEED[b])
        )
    parts = [GOAL, spec]
    if refs:
        parts.append(
            "Past exercises and previous correct counts out of eight:\n"
            + "\n".join(compact([v["obj"], v["hits"], v["round"]]) for v in refs)
        )
    if prior:
        parts.append(
            "Your attempts [problem, hits/8 as a count, sampled answers with correctness and counts]. Improve these ideas for the next student, adapting to the required task.\n"
            + "\n".join(
                compact([x["obj"], x["hits"], x["experience"][:3]]) for x in prior
            )
        )
    if retry:
        parts.append(
            "Retry. Use short valid lines and fresh values. Avoid these already accepted items: "
            + compact(accepted)
        )
        if b == "knights":
            parts.append(
                'For a reliable puzzle start with ["or",2,-2], then let each later speaker affirm or deny a previous one. Try '
                + str(rng.randint(3, 6))
                + " people."
            )
        if b == "crux":
            parts.append(
                "Try a short "
                + rng.choice(["string", "integer list", "word list", "dictionary"])
                + " and just one compatible operation first."
            )
        if b == "trip":
            parts.append("Use only letters ABC and exactly three days entries.")
        if b == "fill":
            parts.append(
                "Use new example strings containing words and digits and one GetToken or GetAll operation."
            )
    if retry >= 2:
        example = [mode, MATH[mode]] if b == "omega6" else SEED[b]
        parts.append(
            "Complete ONE problem only. Use exactly the JSON shape below, changing the content. Never include the scores, other items, or explanations. End immediately after the final bracket.\n"
            + compact(example)
        )
        return "\n".join(parts)
    parts.append(
        f"Output exactly {n} new problems as JSON Lines. One complete JSON value per line, no outer list, blank lines, numbering, markdown, comments, answers or explanation. Stop after line {n}."
    )
    return "\n".join(parts)
